from collections import OrderedDict
from typing import Dict, Optional, Tuple

import numpy as np
from istream_player.config.config import PlayerConfig
from istream_player.core.nes import NESController
# from istream_player.core.buffer import BufferManager
from istream_player.core.module import Module, ModuleOption
from istream_player.models import AdaptationSet

from istream_player.modules.download_buffer import DownloadBufferImpl
from istream_player.modules.enhance_buffer import EnhanceBufferImpl
from istream_player.core.enhancer import Enhancer
from istream_player.core.scheduler import Scheduler
from istream_player.core.bw_meter import BandwidthMeter
import logging

# BONES鎺у埗鍣ㄥ疄鐜扮被 - 缁ф壙鑷狹odule鍜孨ESController鎺ュ彛
# 瀹炵幇鍩轰簬绁炵粡缃戠粶鐨勫寮烘祦濯掍綋鎺у埗绠楁硶锛屼紭鍖栦笅杞藉拰澧炲己鍐崇瓥
@ModuleOption("bones", requires=[DownloadBufferImpl, EnhanceBufferImpl, Enhancer, Scheduler], default=True)
class BONESController(Module, NESController):
    # 鏃ュ織璁板綍鍣?- 鐢ㄤ簬璁板綍BONES鎺у埗鍣ㄧ殑鎿嶄綔鏃ュ織
    log = logging.getLogger("BONESController")
    
    def __init__(self):
        """
        鍒濆鍖朆ONES鎺у埗鍣?
        璁剧疆绠楁硶鍙傛暟鍜岀姸鎬佸彉閲?
        """
        # 璋冪敤鐖剁被鏋勯€犲嚱鏁?
        super().__init__()
        
        # BONES绠楁硶鍙傛暟
        # gamma_p: 鎯╃綒鍙傛暟锛岀敤浜庡钩琛¤川閲忓拰寤惰繜鐨勬潈琛?
        self.gamma_p = 10.
        # V_multiplier: V鍊肩殑涔樻暟锛岀敤浜庤皟鏁存帶鍒跺己搴?
        self.V_multiplier = 1.

        # 澧炲己瀹夊叏绯绘暟 - 鐢ㄤ簬淇濆畧浼拌澧炲己鏃堕棿锛岄伩鍏嶈秴鏃?
        self.enhance_safety = 0.9
        # 娈垫椂闀匡紙姣锛? 浠嶮PD涓幏鍙栫殑鏈€澶ф鎸佺画鏃堕棿
        self.seg_time = None
        # 首次下载标志
        self.first_download = True

    async def setup(self,
                    config: PlayerConfig,
                    download_buffer: DownloadBufferImpl,
                    enhance_buffer: EnhanceBufferImpl,
                    enhancer: Enhancer,
                    scheduler: Scheduler,
                    **kwargs):
        """
        璁剧疆BONES鎺у埗鍣?- 鍒濆鍖栨墍鏈変緷璧栫粍浠跺拰閰嶇疆鍙傛暟
        
        Args:
            config: 鎾斁鍣ㄩ厤缃璞?
            download_buffer: 涓嬭浇缂撳啿鍖哄疄鐜?
            enhance_buffer: 澧炲己缂撳啿鍖哄疄鐜?
            enhancer: 瑙嗛澧炲己鍣?
            scheduler: 璋冨害鍣?
            **kwargs: 鍏朵粬鍙€夊弬鏁?
        """
        # 浠庨厤缃腑璁剧疆缂撳啿鍖哄ぇ灏忥紙杞崲涓烘绉掞級
        self.buffer_size = config.buffer_duration * 1000
        # Store injected dependencies
        self.download_buffer = download_buffer
        self.enhance_buffer = enhance_buffer
        self.enhancer = enhancer
        self.scheduler = scheduler

    def update_selection(self, adaptation_sets: Dict[int, AdaptationSet], index: int) -> Tuple[Dict[int, int], Dict[int, int]]:
        """
        鏇存柊琛ㄧず閫夋嫨 - BONES绠楁硶鐨勪富鍏ュ彛鐐?
        涓烘瘡涓嚜閫傚簲闆嗛€夋嫨鏈€浼樼殑涓嬭浇鍜屽寮哄姩浣滅粍鍚?
        
        Args:
            adaptation_sets: 鑷€傚簲闆嗗瓧鍏?
            index: 褰撳墠娈电储寮?
            
        Returns:
            Tuple[Dict[int, int], Dict[int, int]]: (涓嬭浇鍔ㄤ綔瀛楀吀, 澧炲己鍔ㄤ綔瀛楀吀)
        """
        # 鍒濆鍖?娈垫椂闀匡紙濡傛灉灏氭湭璁剧疆锛?
        if self.seg_time is None:
            # 浠嶮PD涓幏鍙栨渶澶ф鎸佺画鏃堕棿骞惰浆鎹负姣
            self.seg_time = self.scheduler.mpd_provider.mpd.max_segment_duration * 1000  # ms

        # 鍒濆鍖栧姩浣滃瓧鍏?
        download_actions = dict()  # 涓嬭浇鍔ㄤ綔锛氳嚜閫傚簲闆咺D -> 琛ㄧずID
        enhance_actions = dict()   # 澧炲己鍔ㄤ綔锛氳嚜閫傚簲闆咺D -> 澧炲己绾у埆

        # 涓烘瘡涓嚜閫傚簲闆嗛€夋嫨鍔ㄤ綔
        for adaptation_set in adaptation_sets.values():
            if self.first_download:
                # 棣栨涓嬭浇锛氫娇鐢ㄦ渶浣庤川閲忥紙琛ㄧずID=0, 澧炲己绾у埆=0锛?
                download_action, enhance_action = 0, 0
                self.first_download = False
            else:
                # 鍚庣画涓嬭浇锛氫娇鐢˙ONES绠楁硶杩涜鏅鸿兘鍐崇瓥
                download_action, enhance_action = self.bones_decision(adaptation_set)
            # 璁板綍閫夋嫨缁撴灉
            download_actions[adaptation_set.id] = download_action
            enhance_actions[adaptation_set.id] = enhance_action

        return download_actions, enhance_actions

    def bones_decision(self, adaptation_set: AdaptationSet):
        """
        BONES鍐崇瓥绠楁硶 - 涓哄崟涓嚜閫傚簲闆嗛€夋嫨鏈€浼樼殑涓嬭浇鍜屽寮哄姩浣?
        鍩轰簬Lyapunov浼樺寲鐞嗚锛屽钩琛¤川閲忋€佸欢杩熷拰缂撳啿鐘舵€?
        
        Args:
            adaptation_set: 瑕佸鐞嗙殑鑷€傚簲闆?
            
        Returns:
            Tuple[int, int]: (涓嬭浇鍔ㄤ綔, 澧炲己鍔ㄤ綔)
        """
        # 妫€鏌ュ寮哄櫒鏄惁灏辩华
        if not self.enhancer.is_ready():
            # 濡傛灉澧炲己鍣ㄦ湭灏辩华锛屼娇鐢ㄦ渶浣庤川閲?
            return 0, 0

        # 鑾峰彇澧炲己鏃堕棿琛ㄥ苟搴旂敤瀹夊叏绯绘暟锛堣浆鎹负姣锛?
        self.enhance_time = self.enhancer.get_latency_table() * 1000 / self.enhance_safety

        # 鎻愬彇鎵€鏈夎〃绀虹殑姣旂壒鐜?
        bitrate = [representation.bandwidth for representation in adaptation_set.representations.values()]
        # 杞崲涓簄umpy鏁扮粍渚夸簬璁＄畻
        self.bitrate = np.array(bitrate)
        # 璁＄畻娈靛ぇ灏忕煩闃碉細(姣旂壒鐜囨暟閲? 1)
        # 娈靛ぇ灏?= 姣旂壒鐜?* 娈垫椂闀?/ 1000 (杞崲涓哄瓧鑺?
        self.seg_size = np.array(bitrate)[:, None] * self.seg_time / 1000 # (num_bitrate, 1)

        # 鑾峰彇褰撳墠缂撳啿鐘舵€侊紙杞崲涓烘绉掞級
        self.buff_down = self.download_buffer.buffer_level(continuous=True) * 1000  # 涓嬭浇缂撳啿姘翠綅
        self.buff_enh = self.enhance_buffer.buffer_level(continuous=True) * 1000   # 澧炲己缂撳啿姘翠綅
        # 鑾峰彇澧炲己璐ㄩ噺琛紙VMAF鍒嗘暟锛?
        self.vmaf_enh_avg = self.enhancer.get_quality_table()
        
        # 璁板綍缂撳啿鐘舵€佺敤浜庤皟璇?
        self.log.info(f"Download buffer level: {self.buff_down}")
        self.log.info(f"Enhance buffer level: {self.buff_enh}")

        # 鎵цBONES鎺у埗绠楁硶
        self.action_down, self.action_enh = self._bones_control()

        return self.action_down, self.action_enh

    def _bones_control(self):
        """
        BONES鎺у埗绠楁硶鏍稿績瀹炵幇
        鍩轰簬Lyapunov浼樺寲鐞嗚锛岄€氳繃鏈€灏忓寲鐩爣鍑芥暟鏉ラ€夋嫨鏈€浼樺姩浣滅粍鍚?
        
        Returns:
            Tuple[int, int]: (涓嬭浇鍔ㄤ綔, 澧炲己鍔ㄤ綔)
        """
        # 璁＄畻Lyapunov鍙傛暟V
        # V = (缂撳啿鍖哄ぇ灏?- 娈垫椂闀? * 娈垫椂闀?/ (鏈€澶ц川閲忓垎鏁?+ 鎯╃綒鍙傛暟)
        V = (self.buffer_size - self.seg_time) * self.seg_time / (np.max(self.vmaf_enh_avg) + self.gamma_p)
        # 搴旂敤V鍊间箻鏁?
        V = V * self.V_multiplier

        # 璁＄畻鐩爣鍑芥暟鐨?婕傜Щ"閮ㄥ垎
        # 婕傜Щ = 涓嬭浇缂撳啿姘翠綅 * 娈垫椂闀?+ 澧炲己缂撳啿姘翠綅 * 澧炲己鏃堕棿
        # 杩欎唬琛ㄤ簡褰撳墠绯荤粺鐨勫欢杩熺姸鎬?
        obj_drift = self.buff_down * self.seg_time + self.buff_enh * self.enhance_time  # (num_bitrate, num_method + 1)

        # 璁＄畻鐩爣鍑芥暟鐨?濂栧姳"閮ㄥ垎
        # 濂栧姳 = 澧炲己璐ㄩ噺鍒嗘暟 + 鎯╃綒鍙傛暟
        # 杩欎唬琛ㄤ簡閫夋嫨璇ュ姩浣滆兘鑾峰緱鐨勮川閲忔敹鐩?
        obj_reward = self.vmaf_enh_avg + self.gamma_p  # (num_bitrate, num_method + 1)

        # 璁＄畻瀹屾暣鐨勭洰鏍囧嚱鏁?
        # 鐩爣鍑芥暟 = (婕傜Щ - V * 濂栧姳) / 娈靛ぇ灏?
        # 杩欎釜鍏紡骞宠　浜嗗欢杩熸儵缃氬拰璐ㄩ噺濂栧姳锛屽苟鑰冭檻浜嗘澶у皬鐨勫奖鍝?
        obj = (obj_drift - V * obj_reward) / self.seg_size  # (num_bitrate, num_method + 1)

        # 绂佺敤浼氬鑷磋秴鏃剁殑澧炲己閫夐」
        # 濡傛灉澧炲己瀹屾垚鏃堕棿鏅氫簬涓嬭浇鏃堕棿锛屽垯绂佺敤璇ラ€夐」
        mask_late = ((self.buff_enh + self.enhance_time - self.buff_down) > 0)  # (num_bitrate, num_method + 1)
        # 灏嗚秴鏃剁殑閫夐」璁剧疆涓烘棤绌峰ぇ锛岀‘淇濅笉浼氳閫変腑
        obj[mask_late] = np.inf

        # 閫夋嫨浣跨洰鏍囧嚱鏁版渶灏忓寲鐨勫姩浣滅粍鍚?
        decision = obj.argmin()
        # 浠庝竴缁寸储寮曡浆鎹负浜岀淮绱㈠紩
        action_down = decision // obj.shape[1]  # 涓嬭浇鍔ㄤ綔锛堣〃绀篒D锛?
        action_enh = decision % obj.shape[1]   # 澧炲己鍔ㄤ綔锛堝寮虹骇鍒級
        
        return int(action_down), int(action_enh)
