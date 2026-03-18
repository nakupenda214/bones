import asyncio
import logging
import sys
import os
import time
import threading
from datetime import datetime
from asyncio import create_subprocess_exec
from asyncio.subprocess import PIPE
from typing import Dict, Union, Optional
import queue

from istream_player.config.config import PlayerConfig
from istream_player.core.renderer import Renderer
from istream_player.core.downloader import (DownloadEventListener,
                                            DownloadManager)
from istream_player.core.module import Module, ModuleOption
from istream_player.core.mpd_provider import MPDProvider
from istream_player.core.player import Player, PlayerEventListener
from istream_player.models import Segment, State
from istream_player.modules.decoder import DecoderNvCodec, TensorConverter
from istream_player.modules.download_buffer import DownloadBufferImpl
from istream_player.modules.enhance_buffer import EnhanceBufferImpl
from istream_player.core.bw_meter import BandwidthMeter

import pycuda
from OpenGL.GL import *
from OpenGL.GLUT import *
import numpy as np
import PyNvCodec as nvc
import torch


# FPS - 
class FPSLogger:
    def __init__(self, interval=1):
        # 
        self.interval = interval
        # 
        self.framecount = 0
        # 
        self.seconds = time.perf_counter()

        self.fps = 0

    def log(self, titlebar=True, fmt="fps : {0}"):
        # 
        self.framecount += 1
        # 
        if self.seconds + self.interval < time.perf_counter():
            # FPS
            self.fps = self.framecount / self.interval
            # 
            self.framecount = 0
            # 
            self.seconds = time.perf_counter()
            # 
            if titlebar:
                # FPS
                try:
                    glutSetWindowTitle(fmt.format(self.fps).encode('utf-8'))
                except:
                    pass  # 
                return fmt.format(self.fps)
            else:
                # FPS
                return fmt.format(self.fps)
        return None


class FrameRecorder:
    log = logging.getLogger("FrameRecorder")

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        output_path: str,
        file_name: str,
        codec: str = "mp4v",
        max_queue: int = 120,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.output_path = output_path
        self.output_file_name = file_name
        self.codec = codec
        self.queue: queue.Queue = queue.Queue(max_queue)
        self.stop_event = threading.Event()
        self.writer = None
        self.thread: Optional[threading.Thread] = None

        self._init_writer()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        self.log.info(
            "Frame recorder started: %s (%dx%d @ %.2ffps)",
            self.output_path,
            self.width,
            self.height,
            self.fps,
        )

    def _init_writer(self) -> None:
        os.makedirs(self.output_path, exist_ok=True)
        import cv2
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        output_file_name = os.path.join(self.output_path, self.output_file_name)
        self.writer = cv2.VideoWriter(
            output_file_name,
            fourcc,
            self.fps,
            (self.width, self.height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to create video writer at {self.output_path}")

    def submit(self, frame: np.ndarray) -> None:
        if self.stop_event.is_set():
            return
        try:
            self.queue.put_nowait(frame.copy())
        except queue.Full:
            self.log.warning("Frame recorder queue full, dropping a frame")

    def _worker(self) -> None:
        while not self.stop_event.is_set() or not self.queue.empty():
            try:
                frame = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self.writer.write(frame)
            except Exception as exc:
                self.log.error("Failed to write frame: %s", exc)
            finally:
                self.queue.task_done()

    def close(self) -> None:
        if self.stop_event.is_set():
            return
        self.stop_event.set()
        self.queue.join()
        if self.thread is not None:
            self.thread.join()
        if self.writer is not None:
            self.writer.release()
        self.log.info("Frame recorder stopped: %s", self.output_path)


# OpenGL - ModuleRendererPlayerEventListener
# OpenGLCUDA
@ModuleOption("opengl", requires=[Player, DownloadBufferImpl, EnhanceBufferImpl, BandwidthMeter])
class OpenGLRenderer(Module, Renderer, PlayerEventListener):
    # OpenGL
    log = logging.getLogger("OpenGL Renderer")

    def __init__(self) -> None:
        # 
        super().__init__()
        # 
        self.config = None
        # 
        self.width = None
        # 
        self.height = None
        # 
        self.fps = None
        # GPU
        self.data = None
        # CPUGPU
        self.device = None
        self.frame_recorder: Optional[FrameRecorder] = None

        # OpenGL
        self.window_name = "iStream Player - OpenGL"

        # NVIDIA SurfaceGPUCPU
        self.nv_down = None
        # NVIDIA FrameCPUGPU
        self.nv_up = None
        # 
        self.last_render_time = None

        # FPS
        self.fps_logger = FPSLogger()

        # 
        self.task_start = None
        # 
        self.task_total = None

        # GPUSurface
        self.tensor_converter = None

        # 
        self.render_thread = None
        self.stop_flag = False
        self.frame_queue = queue.Queue(maxsize=10)

        # 
        self.current_segment_index = None


        # 
        self.download_buffer = None
        self.enhance_buffer = None
        self.bw_meter = None

        self.current_fps = 0
        self._trace_every_n_frames = 30
        self._trace_global_frame_idx = 0
        self._trace_segment_frame_idx = 0
        self._trace_in_decoder_wrapper = False
        self._trace_last_source = None
        self.gl_initialized = False
        self.pbo = None
        self.cuda_pbo = None
        self.texture = None
        self.cuda_img = None
        self.program = None
        self.vao = None
        self._probe_data = None
        self._last_probe_mean = None
        self._last_probe_sample = None
        self._probe_interval_frames = 5
        self._flicker_delta_threshold = 18.0
        self.enable_probe_debug = False
        self.enable_tensor_retry_protect = False

    #  - OpenGL
    async def setup(self,
                    config: PlayerConfig,
                    player: Player,
                    download_buffer: DownloadBufferImpl,
                    enhance_buffer: EnhanceBufferImpl,
                    bw_meter: BandwidthMeter):
        # 
        player.add_listener(self)
        # 
        self.config = config
        # 
        self.width, self.height = config.display_width, config.display_height
        # 
        self.fps = config.display_fps
        # 
        self.device = config.renderer_device
        self.enable_probe_debug = bool(getattr(config, "opengl_probe_debug", False))
        self.enable_tensor_retry_protect = bool(getattr(config, "opengl_tensor_retry_protect", False))

        # 
        self.download_buffer = download_buffer
        self.enhance_buffer = enhance_buffer
        self.bw_meter = bw_meter

        # NVIDIA SurfaceCPU
        self.nv_down = nvc.PySurfaceDownloader(self.width, self.height, nvc.PixelFormat.RGB, 0)
        self.resizer = nvc.PySurfaceResizer(self.width, self.height, nvc.PixelFormat.RGB, 0)
        # NVIDIA FrameCPU
        self.nv_up = nvc.PyFrameUploader(self.width, self.height, nvc.PixelFormat.RGB, 0)
        # RGB
        self.data = np.zeros((self.width * self.height, 3), np.uint8)
        self._probe_data = np.zeros((self.width * self.height, 3), np.uint8)

        # GPU
        self.tensor_converter = TensorConverter(self.width, self.height, self.width, self.height, 0)

        self.log.info(f"OpenGL Renderer initialized: {self.width}x{self.height} @ {self.fps}fps")

        self._init_recorder()  # 

    # 
    def remain_task(self):
        # 0
        if self.task_start is None:
            return 0
        #  - 
        return max(self.task_total - (time.perf_counter() - self.task_start), 0)

    # 
    def get_current_render_segment_index(self):
        return self.current_segment_index

    #  - 
    async def on_segment_playback_start(self, segments: Dict[int, Segment]):
        """"""
        # 
        if not self.gl_initialized:
            # 
            self.setup_display(self.width, self.height)
            # OpenGL
            self.setup_opengl()
            # 
            self.create_textures()
            # CUDA-GL
            self.cuda_gl_handshake()
            self.gl_initialized = True

        # 
        for as_idx in segments:
            segment = segments[as_idx]
            # 
            self.current_segment_index = (int)(segment.url.split('segment_')[1].split('.')[0])
            self._trace_segment_frame_idx = 0

            self.last_render_time = None
            # 
            self.log.info(f"Rendering segment {segment.url}")

            # 
            if segment.decode_data is None:
                # 
                decoder = DecoderNvCodec(self.config, segment, resize=True)

                # 
                frame_count = 0
                while True:
                    # GLUT10
                    if frame_count % 10 == 0:
                        glutMainLoopEvent()

                    # 
                    surf = decoder.decode_one_frame()

                    # 
                    if surf is None:
                        break

                    # 
                    if self.last_render_time is None:
                        self.last_render_time = time.perf_counter()

                    # 
                    await self._render_one_frame(surf)

                    # 
                    next_render_time = self.last_render_time + 1 / self.fps
                    sleep_time = max(next_render_time - time.perf_counter(), 0)
                    await asyncio.sleep(sleep_time)
                    self.last_render_time = next_render_time
                    frame_count += 1
            else:
                # 
                frame_count = 0
                for item in segment.decode_data:
                    # Fast-complete may append a DecoderWrapper instead of predecoded frames.
                    if hasattr(item, "decode_next_frame"):
                        await self._render_decoder_wrapper(item)
                        continue

                    surf = item
                    # GLUT10
                    if frame_count % 10 == 0:
                        glutMainLoopEvent()

                    # 
                    if self.last_render_time is None:
                        self.last_render_time = time.perf_counter()

                    # 
                    await self._render_one_frame(surf)

                    # 
                    next_render_time = self.last_render_time + 1 / self.fps
                    sleep_time = max(next_render_time - time.perf_counter(), 0)
                    await asyncio.sleep(sleep_time)
                    self.last_render_time = next_render_time
                    frame_count += 1

                # 
                segment.decode_data = None

    async def _render_decoder_wrapper(self, decoder_wrapper):
        """Render frames produced by DecoderWrapper in fast-complete mode."""
        frame_count = 0
        self._trace_in_decoder_wrapper = True
        try:
            while decoder_wrapper.has_more_frames():
                if frame_count % 10 == 0:
                    glutMainLoopEvent()
                surf = decoder_wrapper.decode_next_frame()
                if surf is None:
                    break

                if self.last_render_time is None:
                    self.last_render_time = time.perf_counter()

                await self._render_one_frame(surf)

                next_render_time = self.last_render_time + 1 / self.fps
                sleep_time = max(next_render_time - time.perf_counter(), 0)
                await asyncio.sleep(sleep_time)
                self.last_render_time = next_render_time
                frame_count += 1
        finally:
            self._trace_in_decoder_wrapper = False

    #  - 
    def setup_display(self, width, height):
        # 
        self.log.info(f"Setting up display {width}x{height}")

        # GLUT
        glutInit(sys.argv)
        # RGBA
        glutInitDisplayMode(GLUT_RGBA | GLUT_DOUBLE | GLUT_DEPTH)
        # 
        glutInitWindowSize(width, height)
        # 
        glutInitWindowPosition(100, 100)
        # 
        glutCreateWindow(b"iStream Player - OpenGL")

        # GLUT
        glutDisplayFunc(self._glut_display_callback)

        # 
        glutIdleFunc(None)

        # 
        self.log.info(f"Finished setting up display {width}x{height}")

    # GLUT
    def _glut_display_callback(self):
        # GLUT
        # 
        pass

    # OpenGL
    def setup_opengl(self):
        # 
        self.program = self.compile_shaders()
        # PyCUDA
        import pycuda.autoinit
        import pycuda.gl.autoinit

        # Core-profile-safe VAO creation.
        self.vao = glGenVertexArrays(1)
        glBindVertexArray(self.vao)
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_CULL_FACE)
        glViewport(0, 0, self.width, self.height)

    # 
    def create_textures(self):
        # GL
        self.texture = glGenTextures(1)
        # 0
        glActiveTexture(GL_TEXTURE0)
        # 
        glBindTexture(GL_TEXTURE_2D, self.texture)
        # 2DRGB
        glTexImage2D(
            GL_TEXTURE_2D,
            0,  # 
            GL_RGB,  # 
            self.width,  # 
            self.height,  # 
            0,  # 
            GL_RGB,  # 
            GL_UNSIGNED_BYTE,  # 
            ctypes.c_void_p(0),  # 
        )
        # 
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        # 
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        # 
        glBindTexture(GL_TEXTURE_2D, 0)
        # CUDAGPU
        self.cuda_img = pycuda.gl.RegisteredImage(
            int(self.texture), GL_TEXTURE_2D, pycuda.gl.graphics_map_flags.NONE
        )  # WRITE_DISCARD)

    # CUDA-GL - GPU
    def cuda_gl_handshake(self, force_recreate: bool = False):
        # Create once and reuse across segments to avoid churn/flicker.
        if (not force_recreate) and self.pbo is not None and self.cuda_pbo is not None:
            return
        if self.cuda_pbo is not None:
            try:
                self.cuda_pbo.unregister()
            except Exception:
                pass
            self.cuda_pbo = None
        if self.pbo is not None:
            try:
                glDeleteBuffers(1, [int(self.pbo)])
            except Exception:
                pass
            self.pbo = None

        # PBO
        self.pbo = glGenBuffers(1)
        # PBO
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self.pbo)
        # PBO
        glBufferData(GL_PIXEL_UNPACK_BUFFER, self.data.nbytes, None, GL_DYNAMIC_DRAW)
        # PBO
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
        # PyCUDA
        import pycuda.autoinit
        import pycuda.gl.autoinit

        # CUDA
        self.cuda_pbo = pycuda.gl.RegisteredBuffer(int(self.pbo))

    # 
    def compile_shaders(self):
        # 
        vertex_shader_source = """
        #version 450 core
        out vec2 uv;
        void main( void)
        {
            // Fullscreen triangle: avoids diagonal seams and triangle artifacts.
            const vec2 vertices[3] = vec2[3](
                vec2(-1.0, -1.0),
                vec2( 3.0, -1.0),
                vec2(-1.0,  3.0)
            );
            vec2 pos = vertices[gl_VertexID];
            uv = pos * 0.5 + vec2(0.5, 0.5);
            uv.y = 1.0 - uv.y;
            gl_Position = vec4(pos, 0.0, 1.0);
        }
        """

        # 
        vertex_shader = glCreateShader(GL_VERTEX_SHADER)
        # 
        glShaderSource(vertex_shader, vertex_shader_source)
        # 
        glCompileShader(vertex_shader)

        # 
        fragment_shader_source = """
        #version 450 core
        uniform sampler2D s;
        in vec2 uv;
        out vec4 color;
        void main(void)
        {
            color = vec4(texture(s, uv));
        }
        """

        # 
        fragment_shader = glCreateShader(GL_FRAGMENT_SHADER)
        # 
        glShaderSource(fragment_shader, fragment_shader_source)
        # 
        glCompileShader(fragment_shader)

        # 
        program = glCreateProgram()
        # 
        glAttachShader(program, vertex_shader)
        # 
        glAttachShader(program, fragment_shader)
        # 
        glLinkProgram(program)
        # 
        glDeleteShader(vertex_shader)
        glDeleteShader(fragment_shader)

        return program

    # 
    def to_device(self, surf : nvc.Surface | torch.Tensor):
        # NVIDIA Surface
        if isinstance(surf, nvc.Surface):
            return surf

        # PyTorch
        if isinstance(surf, torch.Tensor):
            # GPU
            surf = surf.cuda()  # move to GPU
            # Ensure tensor writes are visible before NVCodec conversion.
            torch.cuda.synchronize()
            # Surface
            surf = self.tensor_converter.tensor_to_surface(surf)
            # Ensure converted surface is ready before GL copy path reads it.
            torch.cuda.synchronize()
            return surf

        return None

    async def _render_one_frame(self, surf):
        """"""
        try:
            original_type_name = type(surf).__name__
            is_tensor_input = isinstance(surf, torch.Tensor)
            original_tensor = surf if is_tensor_input else None
            # 
            surf = self.to_device(surf)
            if surf is None:
                self.log.warning("Skip unsupported frame object: %s", original_type_name)
                return
            if is_tensor_input and self.enable_tensor_retry_protect and self._is_surface_artifact(surf):
                self.log.warning(
                    "Tensor frame looks abnormal before upload; retry convert once seg=%s frame=%d",
                    self.current_segment_index,
                    self._trace_segment_frame_idx,
                )
                try:
                    retry_tensor = original_tensor.cuda()
                    torch.cuda.synchronize()
                    surf = self.tensor_converter.tensor_to_surface(retry_tensor)
                    torch.cuda.synchronize()
                except Exception as retry_exc:
                    self.log.warning("Retry tensor_to_surface failed: %s", retry_exc)
            if isinstance(surf, nvc.Surface):
                surf = self._resize_surface_if_needed(surf)
            source_kind = "decoder_wrapper" if self._trace_in_decoder_wrapper else ("tensor" if is_tensor_input else "surface")
            source_changed = source_kind != self._trace_last_source
            if source_changed:
                self._trace_last_source = source_kind
                if self.enable_probe_debug:
                    self._log_probe_stats(surf, source_kind, tag="source_changed")
            if self.enable_probe_debug and self._trace_global_frame_idx % self._probe_interval_frames == 0:
                self._log_flicker_probe(surf, source_kind)

            # CPU
            if self.device == "cpu":
                # SurfaceCPUGL
                success = self.nv_down.DownloadSingleSurface(surf, self.data)
                if not success:
                    self.log.info("Could not download Cuda Surface to CPU")
                    return

                # 
                glClearBufferfv(GL_COLOR, 0, (0, 0, 0))
                # 
                glUseProgram(self.program)

                # 0
                glActiveTexture(GL_TEXTURE0)
                # 
                glBindTexture(GL_TEXTURE_2D, self.texture)
                # 
                glTexSubImage2D(
                    GL_TEXTURE_2D,
                    0,  # 
                    0, 0,  # 
                    self.width,  # 
                    self.height,  # 
                    GL_RGB,  # 
                    GL_UNSIGNED_BYTE,  # 
                    self.data,  # 
                )
                if source_changed or (self._trace_segment_frame_idx % self._trace_every_n_frames == 0):
                    self.log.info(
                        "FrameTrace seg=%s seg_frame=%d global_frame=%d source=%s device=cpu surf=%dx%d",
                        self.current_segment_index,
                        self._trace_segment_frame_idx,
                        self._trace_global_frame_idx,
                        source_kind,
                        surf.Width(),
                        surf.Height(),
                    )
            else:
                # GPU
                # 
                glClearBufferfv(GL_COLOR, 0, (0, 0, 0))
                # 
                glUseProgram(self.program)

                # surface.Plane_Ptr()PBOPBO
                src_plane = surf.PlanePtr()
                if is_tensor_input:
                    # Guard against async producer/consumer hazards.
                    pycuda.driver.Context.synchronize()
                expected_row_bytes = self.width * 3
                src_pitch = src_plane.Pitch()
                if src_pitch < expected_row_bytes:
                    self.log.warning(
                        "Skip frame due to invalid pitch: src_pitch=%d < expected_row_bytes=%d",
                        src_pitch, expected_row_bytes
                    )
                    return
                # PBOCUDA
                try:
                    buffer_mapping = self.cuda_pbo.map()
                except Exception as map_exc:
                    if "invalid resource handle" in str(map_exc).lower():
                        self.log.warning("CUDA-GL handle invalid, recreating PBO/CUDA registration")
                        self.cuda_gl_handshake(force_recreate=True)
                        buffer_mapping = self.cuda_pbo.map()
                    else:
                        raise
                # 
                buffptr, buffsize = buffer_mapping.device_ptr_and_size()
                # 2D
                cpy = pycuda.driver.Memcpy2D()
                # 
                cpy.set_src_device(src_plane.GpuMem())
                # 
                cpy.set_dst_device(buffptr)
                # 
                cpy.width_in_bytes = expected_row_bytes
                # 
                cpy.src_pitch = src_pitch
                # 
                cpy.dst_pitch = expected_row_bytes
                # 
                cpy.height = src_plane.Height()
                # 
                cpy(aligned=True)
                # Ensure PBO upload sees fully copied bytes.
                pycuda.driver.Context.synchronize()
                # 
                buffer_mapping.unmap()
                # PBOOpenGL
                glActiveTexture(GL_TEXTURE0)
                glBindTexture(GL_TEXTURE_2D, self.texture)
                glBindBuffer(GL_PIXEL_UNPACK_BUFFER, int(self.pbo))
                glTexSubImage2D(
                    GL_TEXTURE_2D,
                    0,  # 
                    0, 0,  # 
                    self.width,  # 
                    self.height,  # 
                    GL_RGB,  # 
                    GL_UNSIGNED_BYTE,  # 
                    ctypes.c_void_p(0),  # PBO
                )
                if source_changed or (self._trace_segment_frame_idx % self._trace_every_n_frames == 0):
                    self.log.info(
                        "FrameTrace seg=%s seg_frame=%d global_frame=%d source=%s device=cuda surf=%dx%d src_pitch=%d row_bytes=%d height=%d",
                        self.current_segment_index,
                        self._trace_segment_frame_idx,
                        self._trace_global_frame_idx,
                        source_kind,
                        surf.Width(),
                        surf.Height(),
                        src_pitch,
                        expected_row_bytes,
                        src_plane.Height(),
                    )

            # 0
            glActiveTexture(GL_TEXTURE0)
            # 
            glBindTexture(GL_TEXTURE_2D, self.texture)
            # uniform
            glUniform1i(glGetUniformLocation(self.program, b"s"), 0)
            # 
            glDrawArrays(GL_TRIANGLES, 0, 3)

            # 
            glutSwapBuffers()

            # FPS
            fps_text = self.fps_logger.log()
            if fps_text:
                self.current_fps = fps_text
            self._trace_segment_frame_idx += 1
            self._trace_global_frame_idx += 1

        except Exception as e:
            self.log.error(f"Error rendering frame: {e}")

    def _log_probe_stats(self, surf: nvc.Surface, source_kind: str, tag: str):
        if self._probe_data is None:
            return
        try:
            ok = self.nv_down.DownloadSingleSurface(surf, self._probe_data)
            if not ok:
                self.log.warning(
                    "ProbeStats seg=%s seg_frame=%d source=%s tag=%s download_failed",
                    self.current_segment_index,
                    self._trace_segment_frame_idx,
                    source_kind,
                    tag,
                )
                return
            frame = self._probe_data.reshape((self.height, self.width, 3))
            mean_rgb = frame.mean(axis=(0, 1))
            std_rgb = frame.std(axis=(0, 1))
            delta = None
            if self._last_probe_mean is not None:
                delta = float(np.abs(mean_rgb - self._last_probe_mean).mean())
            self._last_probe_mean = mean_rgb
            self.log.info(
                "ProbeStats seg=%s seg_frame=%d source=%s tag=%s mean_rgb=(%.2f,%.2f,%.2f) std_rgb=(%.2f,%.2f,%.2f) delta_prev=%.2f",
                self.current_segment_index,
                self._trace_segment_frame_idx,
                source_kind,
                tag,
                float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]),
                float(std_rgb[0]), float(std_rgb[1]), float(std_rgb[2]),
                -1.0 if delta is None else delta,
            )
        except Exception as probe_exc:
            self.log.warning("ProbeStats failed: %s", probe_exc)

    def _log_flicker_probe(self, surf: nvc.Surface, source_kind: str):
        if self._probe_data is None:
            return
        try:
            ok = self.nv_down.DownloadSingleSurface(surf, self._probe_data)
            if not ok:
                return
            frame = self._probe_data.reshape((self.height, self.width, 3))
            # Downsample by stride for cheap temporal probe.
            sample = frame[::16, ::16, :].astype(np.float32)
            if self._last_probe_sample is not None:
                delta = float(np.abs(sample - self._last_probe_sample).mean())
                if delta >= self._flicker_delta_threshold:
                    self.log.warning(
                        "FlickerProbe seg=%s seg_frame=%d global_frame=%d source=%s delta=%.2f threshold=%.2f",
                        self.current_segment_index,
                        self._trace_segment_frame_idx,
                        self._trace_global_frame_idx,
                        source_kind,
                        delta,
                        self._flicker_delta_threshold,
                    )
            ch_mean = sample.mean(axis=(0, 1))
            low_frac = float((sample < 3).mean())
            high_frac = float((sample > 252).mean())
            max_ch = float(ch_mean.max())
            min_ch = float(ch_mean.min())
            # Catch abnormal near-solid or heavily tinted flashes (black/blue/purple screens).
            if low_frac > 0.82 or high_frac > 0.82 or (max_ch - min_ch) > 80.0:
                self.log.warning(
                    "ArtifactProbe seg=%s seg_frame=%d global_frame=%d source=%s mean_rgb=(%.2f,%.2f,%.2f) low_frac=%.3f high_frac=%.3f",
                    self.current_segment_index,
                    self._trace_segment_frame_idx,
                    self._trace_global_frame_idx,
                    source_kind,
                    float(ch_mean[0]), float(ch_mean[1]), float(ch_mean[2]),
                    low_frac,
                    high_frac,
                )
            self._last_probe_sample = sample
        except Exception as probe_exc:
            self.log.debug("FlickerProbe skipped: %s", probe_exc)

    def _is_surface_artifact(self, surf: nvc.Surface) -> bool:
        if self._probe_data is None:
            return False
        try:
            ok = self.nv_down.DownloadSingleSurface(surf, self._probe_data)
            if not ok:
                return False
            frame = self._probe_data.reshape((self.height, self.width, 3))
            sample = frame[::16, ::16, :].astype(np.float32)
            ch_mean = sample.mean(axis=(0, 1))
            low_frac = float((sample < 3).mean())
            high_frac = float((sample > 252).mean())
            max_ch = float(ch_mean.max())
            min_ch = float(ch_mean.min())
            return low_frac > 0.82 or high_frac > 0.82 or (max_ch - min_ch) > 80.0
        except Exception:
            return False

    #  - 
    def render_one_frame(self, surf: nvc.Surface | torch.Tensor):
        # 
        asyncio.create_task(self._render_one_frame(surf))

    #  - 
    def add_listener(self, listener: PlayerEventListener):
        pass

    def _resize_surface_if_needed(self, surf: nvc.Surface) -> nvc.Surface:
        width = surf.Width()
        height = surf.Height()
        if width == self.width and height == self.height:
            return surf
        resized = self.resizer.Execute(surf)
        return resized or surf

    def _init_recorder(self):
        if self.config is None or not self.config.save_rendered_video:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = getattr(self.config, "save_video_path", r"E:\dev\Code\Python\bones\player\output\video")
        file_name = getattr(self.config, "save_file_name", None)
        if file_name is None:
            file_name = f"render_{timestamp}.mp4"
        else:
            file_name = f"{file_name}_{timestamp}.mp4"

        codec = getattr(self.config, "save_video_codec", "mp4v")
        max_queue = getattr(self.config, "save_video_max_queue", 120)
        self.frame_recorder = FrameRecorder(
            self.width,
            self.height,
            self.fps,
            output_path,
            file_name,
            codec,
            max_queue,
        )
        self.log.info("Recording rendered output to %s", output_path)

    async def cleanup(self):
        """"""
        self._cleanup_resources()
        self.log.info("OpenGL Renderer cleaned up")

    def _cleanup_resources(self):
        if self.frame_recorder:
            self.frame_recorder.close()
            self.frame_recorder = None
        if self.cuda_pbo is not None:
            try:
                self.cuda_pbo.unregister()
            except Exception:
                pass
            self.cuda_pbo = None
        if self.pbo is not None:
            try:
                glDeleteBuffers(1, [int(self.pbo)])
            except Exception:
                pass
            self.pbo = None
        if self.texture is not None:
            try:
                glDeleteTextures(1, [int(self.texture)])
            except Exception:
                pass
            self.texture = None
        if self.program is not None:
            try:
                glDeleteProgram(int(self.program))
            except Exception:
                pass
            self.program = None
        if self.vao is not None:
            try:
                glDeleteVertexArrays(1, [int(self.vao)])
            except Exception:
                pass
            self.vao = None

    def __del__(self):
        """"""
        self._cleanup_resources()
