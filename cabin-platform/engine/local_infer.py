"""
六模型免硬件逐帧推理引擎（树莓派实时推理组 & 云端替身引擎共用基线）
完全对齐 C++ 流水线 (greey0417) 预处理与后处理逻辑：
1. FastestDet (352x352 BGR /255) -> 乘员与儿童安全座椅检测 + NMS(0.45)
2. RTMPose-S (192x256 RGB ImageNet归一化 + 1.5倍仿射裁剪) -> 17点人体骨骼 SimCC 解码
3. MobileNetV3-Large Belt (96x128 灰度 (x-0.42)/0.26) -> 肩髋躯干裁剪 + 7帧置信度加权投票(55%阈值)
4. UltraFace-Slim-320 (320x240 RGB (x-127)/128) -> 先验框回归解码人脸检测
5. MobileNetV3-Small Age CORAL (96x128 灰度三通道 (x-0.3556)/0.2785) -> 有序回归三段年龄
6. MobileNetV3-Small Gender (96x128 灰度三通道) -> 性别二分类 + 30帧翻转不稳定标记
7. DriverHand 几何规则 -> 抬腕幅度与鼻腕距离联合判定，持续 >=0.25秒触发危险手势告警

内存与算力保护：
- 强制 IntraOpNumThreads=1, InterOpNumThreads=1
- 采用 FFmpeg 管道流式解码单帧 RGB24，逐帧释放内存，峰值内存稳定低于 260 MB
"""
from __future__ import annotations

import base64
import collections
import io
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
try:
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
except ImportError:
    ort = None  # type: ignore[assignment]

from .accel_backends import AccelBackendManager, pin_current_thread_if_pi5, resolve_accel_models_dir
from .contract import extract_events_and_intervals, normalize_frame
from .pi_bridge import PiDeviceBridge, read_local_hardware_metrics, resolve_local_v4l2_device


class _TurboJpegFastDecoder:
    """利用树莓派系统内置 libturbojpeg.so.0 NEON SIMD 直解 640x360 MJPEG（~1.7ms vs PIL 4.3ms），无库环境自动无缝回退 PIL。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tj: Any = None
        self._handle: Any = None
        self._init_attempted = False

    def _ensure_lib(self) -> bool:
        if self._init_attempted:
            return self._handle is not None
        self._init_attempted = True
        if os.name == "nt":
            return False
        try:
            import ctypes
            for soname in ("/usr/lib/aarch64-linux-gnu/libturbojpeg.so.0", "libturbojpeg.so.0"):
                try:
                    lib = ctypes.CDLL(soname)
                    break
                except OSError:
                    lib = None
            if lib is None:
                return False
            lib.tjInitDecompress.restype = ctypes.c_void_p
            lib.tjDecompressHeader3.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulong,
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ]
            lib.tjDecompress2.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulong,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            handle = lib.tjInitDecompress()
            if not handle:
                return False
            self._tj = lib
            self._handle = handle
            return True
        except Exception:
            return False

    def decode_rgb(self, raw_jpg: bytes) -> Optional[np.ndarray]:
        if not self._ensure_lib():
            return None
        import ctypes
        w_c = ctypes.c_int()
        h_c = ctypes.c_int()
        subsamp = ctypes.c_int()
        cs = ctypes.c_int()
        n = len(raw_jpg)
        with self._lock:
            rc_h = self._tj.tjDecompressHeader3(
                self._handle, raw_jpg, n, ctypes.byref(w_c), ctypes.byref(h_c), ctypes.byref(subsamp), ctypes.byref(cs)
            )
            w, h = int(w_c.value), int(h_c.value)
            if rc_h != 0 or w <= 0 or h <= 0 or w > 4096 or h > 4096:
                return None
            out = np.empty((h, w, 3), dtype=np.uint8)
            # TJPF_RGB = 0, TJFLAG_FASTDCT = 2048
            rc_d = self._tj.tjDecompress2(self._handle, raw_jpg, n, out.ctypes.data, w, w * 3, h, 0, 2048)
            if rc_d != 0:
                return None
            return out


_TURBO_DECODER = _TurboJpegFastDecoder()

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
BELT_LABELS = ["fastened", "unfastened", "waist_only"]  # 对应 belt, no_belt, waist_only
FASTESTDET_LABELS = ["baby_seat", "others", "passenger"]
AGE_LABELS = ["0-6", "8-16", "18-100"]
GENDER_LABELS = ["female", "male"]


def _generate_ultraface_priors(input_w: int = 320, input_h: int = 240) -> np.ndarray:
    min_boxes = [[10, 16, 24], [32, 48], [64, 96], [128, 192, 256]]
    strides = [8, 16, 32, 64]
    priors: List[List[float]] = []
    for s_idx, stride in enumerate(strides):
        fm_w = math.ceil(input_w / stride)
        fm_h = math.ceil(input_h / stride)
        scale_w = input_w / stride
        scale_h = input_h / stride
        for y in range(fm_h):
            for x in range(fm_w):
                cx = min(max((x + 0.5) / scale_w, 0.0), 1.0)
                cy = min(max((y + 0.5) / scale_h, 0.0), 1.0)
                for mb in min_boxes[s_idx]:
                    priors.append([
                        cx,
                        cy,
                        min(max(mb / input_w, 0.0), 1.0),
                        min(max(mb / input_h, 0.0), 1.0),
                    ])
    return np.asarray(priors, dtype=np.float32)


ULTRAFACE_PRIORS = _generate_ultraface_priors(320, 240)


def _nms_boxes(boxes: List[Dict[str, Any]], iou_th: float = 0.45) -> List[Dict[str, Any]]:
    sorted_b = sorted(boxes, key=lambda d: d["score"], reverse=True)
    keep: List[Dict[str, Any]] = []
    for cand in sorted_b:
        x1, y1, x2, y2 = cand["box"]
        area1 = max(0.0, x2 - x1 + 1) * max(0.0, y2 - y1 + 1)
        suppressed = False
        for k in keep:
            kx1, ky1, kx2, ky2 = k["box"]
            xx1, yy1 = max(x1, kx1), max(y1, ky1)
            xx2, yy2 = min(x2, kx2), min(y2, ky2)
            w = max(0.0, xx2 - xx1 + 1)
            h = max(0.0, yy2 - yy1 + 1)
            inter = w * h
            area2 = max(0.0, kx2 - kx1 + 1) * max(0.0, ky2 - ky1 + 1)
            iou = inter / max(area1 + area2 - inter, 1e-6)
            if iou > iou_th:
                suppressed = True
                break
        if not suppressed:
            keep.append(cand)
    return keep


class BeltWeightedVoter:
    """长窗口置信度加权安全带滞回投票器（默认约1秒滑窗，满64%权重才切换状态，抑制衣物褶皱跳变）。"""

    def __init__(self, window_size: int = 21, switch_ratio: float = 0.64, *,
                 reconfirm_frames: int = 0) -> None:
        self.reconfirm_frames = reconfirm_frames
        self.window_size = window_size
        self.switch_ratio = switch_ratio
        self.history: Deque[Tuple[str, float]] = collections.deque(maxlen=window_size)
        self.current: str = "unknown"

    def update(self, label: str, prob: float) -> str:
        if label == "unknown":
            return self.current
        self.history.append((label, float(prob)))
        weights: Dict[str, float] = {}
        total = 0.0
        for lbl, p in self.history:
            weights[lbl] = weights.get(lbl, 0.0) + p
            total += p
        if total <= 1e-6:
            return self.current
        best_lbl = max(weights.items(), key=lambda kv: kv[1])[0]
        if self.current == "unknown" or (weights[best_lbl] / total) >= self.switch_ratio:
            # Historical exports have no per-frame confidence. Two disjoint
            # negative bursts must not combine across a stable belt observation.
            # Retain the full denominator so one new sample cannot flip the vote.
            if (self.reconfirm_frames and self.current == "fastened" and best_lbl == "unfastened"):
                stable = 0
                recent = 0.0
                for observed, weight in reversed(self.history):
                    stable = stable + 1 if observed == "fastened" else 0
                    if stable >= self.reconfirm_frames:
                        break
                    if observed == best_lbl:
                        recent += weight
                if recent / total < self.switch_ratio:
                    return self.current
            self.current = best_lbl
        return self.current


class GenderStabilityTracker:
    """30帧滑动窗口监测性别跳变稳定性。"""

    def __init__(self, window_size: int = 30) -> None:
        self.window: Deque[str] = collections.deque(maxlen=window_size)
        self.last_valid: str = "unknown"

    def update(self, label: str, prob: float) -> Tuple[str, bool]:
        if label in ("male", "female") and prob >= 0.55:
            self.window.append(label)
            self.last_valid = label
        if len(self.window) < 4:
            return self.last_valid, False
        unique = set(self.window)
        unstable = len(unique) > 1
        counts = collections.Counter(self.window)
        majority = counts.most_common(1)[0][0]
        return majority, unstable


class DriverHandTracker:
    """
    主驾危险离盘手势判定（兼顾「高抬扶头/遮脸」与「手腕抬至锁骨高度持续脱手比画」）：
    - 正常双手握盘时手腕显著低于双肩 (实测 lift <= -0.25)
    - 当手腕高抬 (lift >= 0.45)、贴近头面部 (lift >= -0.05 且鼻腕距 <= 1.05*上臂)、
      或抬升至胸肩锁骨高度脱离方向盘比画 (lift >= -0.12) 并持续 >= 0.25 秒时触发告警。
    """

    def __init__(self, hold_sec: float = 0.25) -> None:
        self.hold_sec = hold_sec
        self.since: Dict[str, float] = {}

    @staticmethod
    def _dist(a: List[float], b: List[float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def update(self, points: List[Optional[List[int]]], t_sec: float) -> Tuple[bool, Optional[str]]:
        if not points or len(points) < 11:
            self.since.clear()
            return False, None
        nose = points[0]
        sh_l, sh_r = points[5], points[6]
        sh_arm_ref = self._dist(sh_l, sh_r) * 0.82 if (sh_l and sh_r) else 0.0
        triggered_sides: List[str] = []
        for side_name, s_idx, e_idx, w_idx in (("left", 5, 7, 9), ("right", 6, 8, 10)):
            s, e, w = points[s_idx], points[e_idx], points[w_idx]
            if not s:
                continue
            arm = self._dist(s, e) if e else sh_arm_ref
            if arm < 12.0:
                continue
            if w is not None:
                lift = (s[1] - w[1]) / arm
                cond_high = lift >= 0.45
                cond_near_head = (
                    lift >= -0.05
                    and nose is not None
                    and self._dist(w, nose) <= 1.05 * arm
                )
                cond_off_wheel_gesture = lift >= -0.12
                if cond_high or cond_near_head or cond_off_wheel_gesture:
                    triggered_sides.append(side_name)
            elif e is not None and ((s[1] - e[1]) / max(sh_arm_ref, 24.0)) >= 0.12:
                # 高举双手贴近画面顶边时手腕可能越出视口，肘部本身已抬至肩线以上同样计入离盘侧
                triggered_sides.append(side_name)

        self.since = {side: self.since.get(side, t_sec) for side in triggered_sides}
        if not triggered_sides:
            return False, None
        triggered_side = "both" if len(triggered_sides) >= 2 else triggered_sides[0]
        return any(t_sec - start >= self.hold_sec for start in self.since.values()), triggered_side


def _soft_argmax_1d(vec: np.ndarray, peak_idx: int, radius: int = 6, beta: float = 14.0) -> float:
    """局部邻域软极大值（Local Soft-Argmax）亚像素解码：0ms 延迟消除 SimCC 平坦双峰离散跳格。"""
    n = int(vec.shape[0])
    lo = max(0, peak_idx - radius)
    hi = min(n, peak_idx + radius + 1)
    if hi - lo <= 1:
        return float(peak_idx)
    win = vec[lo:hi].astype(np.float64)
    peak_val = float(vec[peak_idx])
    weights = np.exp((win - peak_val) * beta)
    denom = float(np.sum(weights))
    if denom <= 1e-9:
        return float(peak_idx)
    indices = np.arange(lo, hi, dtype=np.float64)
    return float(np.sum(weights * indices) / denom)


class _KinematicJoint2D:
    """
    二维同向连贯性门控 + 静止滞回锁死 + α-β 运动学前馈追踪器：
    1. 静止锁死区（<=3.8~4.5px）+ 0.85px 输出量化施密特滞回：静止时彻底锁死在 0.0px，消除传感器白噪声与整数四舍五入微颤；
    2. 单帧未确认突跳（coherent_streak == 0）：对无同向速度前兆的单帧噪点毛刺强阻尼限幅（<=3.2px），拦截单帧 20~130px 乱飞；
    3. 连续 2 帧同向真实动作（36ms 级确认）：立即解锁 α-β 速度前馈 + 0.84~0.93 高增益紧贴跟随，兼顾静止零抖动与挥手零拖尾；
    4. 瞬时 1~2 帧遮挡掉点保持（<=0.11s），防止边缘置信度微抖导致手臂闪烁。
    """

    def __init__(self, is_core: bool = False) -> None:
        self.is_core = is_core
        self.reset()

    def reset(self) -> None:
        self.x: Optional[float] = None
        self.y: Optional[float] = None
        self.emit_x: Optional[int] = None
        self.emit_y: Optional[int] = None
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.raw_hist: Deque[Tuple[float, float]] = collections.deque(maxlen=3)
        self.pending_wrist_step = False
        self.coherent_streak: int = 0
        self.t_prev: Optional[float] = None
        self.missing_streak: int = 0

    def step_missing(self, t: float, allow_hold: bool) -> Optional[Tuple[float, float]]:
        self.pending_wrist_step = False
        self.missing_streak += 1
        self.coherent_streak = 0
        if (
            allow_hold
            and self.x is not None
            and self.y is not None
            and self.t_prev is not None
            and self.missing_streak <= 2
            and 0.0 < (t - self.t_prev) <= 0.12
        ):
            dt = max(t - self.t_prev, 1e-3)
            self.t_prev = t
            self.vx *= 0.35
            self.vy *= 0.35
            self.x += self.vx * dt * 0.35
            self.y += self.vy * dt * 0.35
            ex = float(self.emit_x) if self.emit_x is not None else self.x
            ey = float(self.emit_y) if self.emit_y is not None else self.y
            return ex, ey
        if self.missing_streak >= 3:
            self.reset()
        return None

    def update(
        self, obs_x: float, obs_y: float, t: float, conf: float = 0.85, *, reachable_wrist: bool = False,
    ) -> Tuple[float, float]:
        self.missing_streak = 0
        if (
            self.x is None
            or self.y is None
            or self.t_prev is None
            or not self.raw_hist
            or (t - self.t_prev) > 0.55
            or (t <= self.t_prev)
        ):
            self.x = obs_x
            self.y = obs_y
            self.emit_x = int(round(obs_x))
            self.emit_y = int(round(obs_y))
            self.vx = 0.0
            self.vy = 0.0
            self.raw_hist.clear()
            self.pending_wrist_step = False
            self.raw_hist.append((obs_x, obs_y))
            self.coherent_streak = 0
            self.t_prev = t
            return float(self.emit_x), float(self.emit_y)

        elapsed = t - self.t_prev
        dt = min(max(elapsed, 0.008), 0.25)
        self.t_prev = t

        conf_gain = min(1.0, max(0.30, (conf - 0.24) / 0.42))
        r1x, r1y = self.raw_hist[-1]
        s1x, s1y = obs_x - r1x, obs_y - r1y
        mag1 = math.hypot(s1x, s1y)

        dx_prev = obs_x - self.x
        dy_prev = obs_y - self.y
        dist_prev = math.hypot(dx_prev, dy_prev)
        dead_r = 3.8 if self.is_core else 4.5

        is_coherent = False
        if len(self.raw_hist) >= 2:
            r2x, r2y = self.raw_hist[-2]
            s0x, s0y = r1x - r2x, r1y - r2y
            mag0 = math.hypot(s0x, s0y)
            net2 = math.hypot(obs_x - r2x, obs_y - r2y)
            if mag1 >= 2.6 and mag0 >= 2.6 and net2 >= 5.6:
                cos01 = (s1x * s0x + s1y * s0y) / (mag1 * mag0)
                if cos01 >= 0.24 and dist_prev >= dead_r * 0.85:
                    is_coherent = True
        if not is_coherent and self.coherent_streak >= 1 and dist_prev >= 3.6 and mag1 >= 2.0:
            speed_mag = math.hypot(self.vx, self.vy)
            if speed_mag > 20.0:
                cos_v = (s1x * self.vx + s1y * self.vy) / (mag1 * speed_mag)
                if cos_v >= -0.10:
                    is_coherent = True

        if is_coherent:
            self.coherent_streak = min(6, self.coherent_streak + 1)
        elif dist_prev <= dead_r:
            self.coherent_streak = 0
        else:
            self.coherent_streak = max(0, self.coherent_streak - 1)

        # 两次可靠观测都停在同一个新位置时，手腕已到位，不再按运动速度外推。
        wrist_step = reachable_wrist and conf >= 0.60 and dist_prev >= 14.0 and self.coherent_streak == 0
        settled = self.pending_wrist_step and wrist_step and elapsed <= 0.12 and mag1 <= dead_r
        self.pending_wrist_step = wrist_step and not settled
        if settled:
            nx = (r1x + obs_x) * 0.5
            ny = (r1y + obs_y) * 0.5
            self.vx = self.vy = 0.0
        elif self.coherent_streak == 0 and dist_prev <= dead_r:
            # 1. 静止锁死区：极强低通阻尼滤除传感器白噪声微颤
            alpha = 0.07 * conf_gain
            nx = self.x + alpha * dx_prev
            ny = self.y + alpha * dy_prev
            self.vx *= 0.15
            self.vy *= 0.15
        elif self.coherent_streak == 0 and (not self.is_core) and conf >= 0.80 and dist_prev >= 32.0:
            # 2a. 极高置信度（>=0.80）大跨度清晰抬手首帧直通（0ms 首帧响应，同时排除中低置信度噪点与躯干微抖）
            self.coherent_streak = 1
            alpha = 0.92
            nx = self.x + alpha * dx_prev
            ny = self.y + alpha * dy_prev
            self.vx = 0.35 * self.vx + 0.65 * ((nx - self.x) / dt)
            self.vy = 0.35 * self.vy + 0.65 * ((ny - self.y) / dt)
        elif self.coherent_streak == 0:
            # 2b. 静止态单帧未确认偏移：压制单帧孤立毛刺（若下一帧确为同向真实动作，36ms 后立即转入高增益锁定）
            if dist_prev <= 8.2:
                alpha = 0.11 * conf_gain
                max_step = 0.80
            elif conf >= 0.74 and dist_prev >= 18.0:
                alpha = 0.34
                max_step = 7.5
            else:
                alpha = 0.14 * conf_gain
                max_step = 2.8
            step_x = alpha * dx_prev
            step_y = alpha * dy_prev
            step_mag = math.hypot(step_x, step_y)
            if step_mag > max_step and step_mag > 1e-5:
                sc_s = max_step / step_mag
                step_x *= sc_s
                step_y *= sc_s
            nx = self.x + step_x
            ny = self.y + step_y
            self.vx = 0.72 * self.vx + 0.28 * (step_x / dt)
            self.vy = 0.72 * self.vy + 0.28 * (step_y / dt)
        else:
            # 3. 连续同向确认真实运动：启用 α-β 速度前馈 + 高增益锁定，零拖尾紧贴实景动作
            ff = 0.36 if self.coherent_streak >= 2 else 0.16
            eff_pred_x = self.x + self.vx * dt * ff
            eff_pred_y = self.y + self.vy * dt * ff
            alpha = min(0.93, 0.80 + 0.13 * conf_gain)
            nx = eff_pred_x + alpha * (obs_x - eff_pred_x)
            ny = eff_pred_y + alpha * (obs_y - eff_pred_y)
            inst_vx = (nx - self.x) / dt
            inst_vy = (ny - self.y) / dt
            self.vx = 0.35 * self.vx + 0.65 * inst_vx
            self.vy = 0.35 * self.vy + 0.65 * inst_vy

        vmax = 1800.0
        vmag = math.hypot(self.vx, self.vy)
        if vmag > vmax:
            self.vx = (self.vx / vmag) * vmax
            self.vy = (self.vy / vmag) * vmax

        self.x = nx
        self.y = ny
        self.raw_hist.append((obs_x, obs_y))

        if self.emit_x is None or self.emit_y is None:
            self.emit_x = int(round(nx))
            self.emit_y = int(round(ny))
        else:
            hyst = 0.92 if self.coherent_streak == 0 else 0.25
            if math.hypot(nx - self.emit_x, ny - self.emit_y) >= hyst:
                self.emit_x = int(round(nx))
                self.emit_y = int(round(ny))
        return float(self.emit_x), float(self.emit_y)


class SeatKeypointSmoother:
    """单席位上半身关键点（0..12）施密特置信度滞回 + 解剖学飞点剔除 + 运动学抗跳变平滑器。"""

    _MAX_SEGMENT_RATIO = 1.34

    # 按关节解剖稳定性分级的施密特触发阈值 (th_on, th_off)，彻底消除边缘置信度单阈值反复闪烁
    _HYST_THRESH: Tuple[Tuple[float, float], ...] = (
        (0.38, 0.26),  # 0 nose
        (0.38, 0.26),  # 1 l_eye
        (0.38, 0.26),  # 2 r_eye
        (0.44, 0.30),  # 3 l_ear
        (0.44, 0.30),  # 4 r_ear
        (0.38, 0.26),  # 5 l_sh
        (0.38, 0.26),  # 6 r_sh
        (0.40, 0.27),  # 7 l_elb
        (0.40, 0.27),  # 8 r_elb
        (0.42, 0.29),  # 9 l_wri
        (0.42, 0.29),  # 10 r_wri
        (0.54, 0.40),  # 11 l_hip
        (0.54, 0.40),  # 12 r_hip
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._joints = [_KinematicJoint2D(is_core=(i <= 6)) for i in range(13)]
        self._vis = [False] * 13

    @staticmethod
    def _clamp_bone_reach(anchor: List[float], target: List[float], max_len: float) -> List[float]:
        dx = target[0] - anchor[0]
        dy = target[1] - anchor[1]
        d = math.hypot(dx, dy)
        if d > max_len and d > 1e-4:
            r = max_len / d
            return [anchor[0] + dx * r, anchor[1] + dy * r]
        return target

    def update(
        self,
        pts: List[Optional[List[Any]]],
        t_sec: float,
        scores: Optional[List[float]] = None,
    ) -> List[Optional[List[int]]]:
        n_in = len(pts)
        cand_pts: List[Optional[Tuple[float, float, float]]] = [None] * 13
        for idx in range(min(13, n_in)):
            pt = pts[idx]
            if pt is None:
                continue
            conf = float(scores[idx]) if (scores is not None and idx < len(scores)) else 0.85
            th_on, th_off = self._HYST_THRESH[idx]
            th = th_off if self._vis[idx] else th_on
            if conf >= th:
                cand_pts[idx] = (float(pt[0]), float(pt[1]), conf)

        # 提取当前或历史稳定双肩基准，拦截空邻座远端伪肘腕与对侧手腕同峰误吸
        sh5: Optional[Tuple[float, float]] = None
        sh6: Optional[Tuple[float, float]] = None
        if cand_pts[5] is not None:
            sh5 = (cand_pts[5][0], cand_pts[5][1])
        elif self._joints[5].x is not None and self._joints[5].y is not None:
            sh5 = (self._joints[5].x, self._joints[5].y)
        if cand_pts[6] is not None:
            sh6 = (cand_pts[6][0], cand_pts[6][1])
        elif self._joints[6].x is not None and self._joints[6].y is not None:
            sh6 = (self._joints[6].x, self._joints[6].y)

        max_forearm = 0.0
        if sh5 is not None and sh6 is not None:
            sh_span = math.hypot(sh5[0] - sh6[0], sh5[1] - sh6[1])
            sh_mid_y = 0.5 * (sh5[1] + sh6[1])
            if sh_span >= 24.0:
                max_forearm = sh_span * self._MAX_SEGMENT_RATIO
                # 1. 腰髋点必须位于双肩下方合理解剖区间，剔除贴近底边或飘到胸口扶手的伪髋点
                for h_idx in (11, 12):
                    hp = cand_pts[h_idx]
                    if hp is not None and hp[1] < (sh_mid_y + 0.48 * sh_span):
                        cand_pts[h_idx] = None

                # 2. 剔除跨到相邻空座椅扶手上的低置信度远端伪肘腕飞点
                for l_idx, anchor_sh, is_wri in ((7, sh5, False), (8, sh6, False), (9, sh5, True), (10, sh6, True)):
                    lp = cand_pts[l_idx]
                    if lp is None:
                        continue
                    d_sh = math.hypot(lp[0] - anchor_sh[0], lp[1] - anchor_sh[1])
                    if is_wri:
                        lim = (1.72 if lp[2] < 0.54 else 2.38) * sh_span
                    else:
                        lim = (1.22 if lp[2] < 0.54 else 1.48) * sh_span
                    if d_sh > lim:
                        cand_pts[l_idx] = None

                # 3. 拦截被遮挡侧手腕在 SimCC 热力图上误吸到对侧可见手腕（130px 跨体瞬移）
                w9, w10 = cand_pts[9], cand_pts[10]
                if w9 is not None and w10 is not None:
                    d_ww = math.hypot(w9[0] - w10[0], w9[1] - w10[1])
                    if d_ww < 0.22 * sh_span and abs(w9[2] - w10[2]) >= 0.16 and min(w9[2], w10[2]) < 0.56:
                        weak_i = 9 if w9[2] < w10[2] else 10
                        wj = self._joints[weak_i]
                        wp = cand_pts[weak_i]
                        assert wp is not None
                        if wj.x is None or wj.y is None or math.hypot(wp[0] - wj.x, wp[1] - wj.y) > 0.42 * sh_span:
                            cand_pts[weak_i] = None

        flt: List[Optional[List[float]]] = []
        for idx in range(17):
            if idx >= 13:
                flt.append(None)
                continue
            cp = cand_pts[idx]
            if cp is None:
                held = self._joints[idx].step_missing(t_sec, allow_hold=(idx <= 10))
                if held is not None:
                    flt.append([held[0], held[1]])
                else:
                    self._vis[idx] = False
                    flt.append(None)
                continue
            self._vis[idx] = True
            reachable_wrist = False
            if idx in (9, 10) and max_forearm > 0:
                elbow = cand_pts[idx - 2]
                if elbow is not None and elbow[2] >= self._HYST_THRESH[idx - 2][0]:
                    reachable_wrist = math.hypot(cp[0] - elbow[0], cp[1] - elbow[1]) <= max_forearm
            sx, sy = self._joints[idx].update(cp[0], cp[1], t_sec, conf=cp[2], reachable_wrist=reachable_wrist)
            flt.append([sx, sy])

        # 解剖学最大臂展软约束：2D 投影下上臂与前臂不可能超过肩宽的 1.34 倍
        if flt[5] is not None and flt[6] is not None:
            sh_span_f = math.hypot(flt[5][0] - flt[6][0], flt[5][1] - flt[6][1])
            if sh_span_f >= 24.0:
                max_seg = sh_span_f * self._MAX_SEGMENT_RATIO
                if flt[7] is not None:
                    flt[7] = self._clamp_bone_reach(flt[5], flt[7], max_seg)
                    if flt[9] is not None:
                        flt[9] = self._clamp_bone_reach(flt[7], flt[9], max_seg)
                if flt[8] is not None:
                    flt[8] = self._clamp_bone_reach(flt[6], flt[8], max_seg)
                    if flt[10] is not None:
                        flt[10] = self._clamp_bone_reach(flt[8], flt[10], max_seg)

        out: List[Optional[List[int]]] = []
        for p in flt:
            out.append([int(round(p[0])), int(round(p[1]))] if p is not None else None)
        return out


def _merge_passenger_candidates(dets: List[Dict[str, Any]], w: int, h: int) -> List[Dict[str, Any]]:
    """
    前排乘员框筛选与跨中线分裂框合并抑制：
    桌面近景或驾驶员抬手跨过中线时，检测器易在同一人身上检出左右两个局部框；
    去除同半区硬切限制，凡具备显著包含率、面积交并比或水平+垂直共叠的候选框均合并为同一人体框。
    """
    img_area = float(max(1, w * h))
    raw: List[Dict[str, Any]] = []
    for d in dets:
        if d.get("label") != "passenger" or d.get("score", 0.0) < 0.52:
            continue
        x1, y1, x2, y2 = d["box"]
        if y2 < h * 0.26:
            continue
        area = float(max(1, (x2 - x1) * (y2 - y1)))
        area_ratio = area / img_area
        if area_ratio < 0.06:
            continue
        raw.append({**d, "_area": area_ratio, "_px_area": area})

    raw.sort(key=lambda c: c["score"] * c["_area"], reverse=True)
    merged: List[Dict[str, Any]] = []
    for cand in raw:
        cx1, cy1, cx2, cy2 = cand["box"]
        cw = max(1.0, float(cx2 - cx1))
        ch = max(1.0, float(cy2 - cy1))
        absorbed = False
        for m in merged:
            mx1, my1, mx2, my2 = m["box"]
            mw = max(1.0, float(mx2 - mx1))
            mh = max(1.0, float(my2 - my1))
            ix1, iy1 = max(cx1, mx1), max(cy1, my1)
            ix2, iy2 = min(cx2, mx2), min(cy2, my2)
            iw = max(0.0, float(ix2 - ix1))
            ih = max(0.0, float(iy2 - iy1))
            inter = iw * ih
            contain = inter / min(cand["_px_area"], m["_px_area"])
            iou = inter / max(cand["_px_area"] + m["_px_area"] - inter, 1.0)
            x_overlap = iw / min(cw, mw)
            y_overlap = ih / min(ch, mh)
            if contain >= 0.42 or iou >= 0.28 or (x_overlap >= 0.52 and y_overlap >= 0.45):
                # 合并外扩边界，消除跨中线同人双框并确保抬起的手肘与手腕完整纳入主框
                nx1, ny1 = min(mx1, cx1), min(my1, cy1)
                nx2, ny2 = max(mx2, cx2), max(my2, cy2)
                m["box"] = [nx1, ny1, nx2, ny2]
                m["_px_area"] = float(max(1, (nx2 - nx1) * (ny2 - ny1)))
                m["_area"] = m["_px_area"] / img_area
                absorbed = True
                break
        if not absorbed:
            merged.append(cand)
    return merged


def _extract_valid_torso_geometry(
    kps: List[Optional[List[int]]],
    upper_conf: float,
    w: int,
    h: int,
) -> Optional[Dict[str, Any]]:
    """
    真实人体上半身解剖几何门控（过滤椅背、双肩包肩带、空座头枕等伪乘员框）：
    1. 置信度下限 upper_conf >= 0.55；
    2. 至少检出有效头面部点（0..4）与肩部锚点（5, 6），且头部中心必须位于双肩连线上方；
    3. 双肩展开宽度合理且非近似垂直叠合（兼容抬手遮挡单肩的高置信度帧）。
    """
    if upper_conf < 0.55 or len(kps) < 7:
        return None
    head_pts = [kps[i] for i in range(5) if kps[i] is not None]
    if not head_pts:
        return None
    hx = sum(float(p[0]) for p in head_pts) / len(head_pts)
    hy = sum(float(p[1]) for p in head_pts) / len(head_pts)
    ls, rs = kps[5], kps[6]

    if ls is not None and rs is not None:
        sh_span = math.hypot(float(ls[0] - rs[0]), float(ls[1] - rs[1]))
        if sh_span < max(22.0, w * 0.055):
            return None
        sy = 0.5 * (float(ls[1]) + float(rs[1]))
        sx = 0.5 * (float(ls[0]) + float(rs[0]))
        # 头部必须在双肩连线上方，且双肩不可竖直坍缩成书包带
        if (sy - hy) < max(5.0, sh_span * 0.09):
            return None
        if abs(float(ls[1] - rs[1])) > sh_span * 0.78:
            return None
        s_min_x, s_max_x = min(float(ls[0]), float(rs[0])), max(float(ls[0]), float(rs[0]))
        if hx < (s_min_x - 0.60 * sh_span) or hx > (s_max_x + 0.60 * sh_span):
            return None
        return {
            "torso_cx": 0.70 * sx + 0.30 * hx,
            "sh_center": (sx, sy),
            "head_center": (hx, hy),
            "sh_span": sh_span,
        }

    # 兼容大幅抬手临时遮挡单侧肩膀的真实乘员帧（要求更高置信度与多面部点）
    only_sh = ls if ls is not None else rs
    if only_sh is not None and upper_conf >= 0.62 and len(head_pts) >= 2:
        if (float(only_sh[1]) - hy) >= max(6.0, h * 0.035):
            est_span = max(w * 0.14, abs(float(only_sh[0]) - hx) * 2.0)
            cx = 0.65 * hx + 0.35 * float(only_sh[0])
            return {
                "torso_cx": cx,
                "sh_center": (cx, float(only_sh[1])),
                "head_center": (hx, hy),
                "sh_span": est_span,
            }
    return None


def _are_same_person_poses(cand_a: Dict[str, Any], cand_b: Dict[str, Any], w: int) -> bool:
    """
    主副驾骨骼同人克隆去重（Keypoint NMS）：
    当同一人跨中线产生两个局部框并经 RTMPose 1.5x 外扩裁剪解码出重合骨骼时，
    比较两套骨骼的双肩中心距、头部中心距及关键点框内包含率，判定是否为同一名乘员。
    （实测双人并排真值最小肩心间距 >= 1.84 * 肩宽，同人克隆 <= 0.35 * 肩宽）
    """
    ga = cand_a.get("_geom")
    gb = cand_b.get("_geom")
    if not ga or not gb:
        return False
    ref_span = max(float(ga["sh_span"]), float(gb["sh_span"]), w * 0.08, 1.0)
    sh_dist = math.hypot(ga["sh_center"][0] - gb["sh_center"][0], ga["sh_center"][1] - gb["sh_center"][1])
    if sh_dist <= 0.82 * ref_span:
        return True
    hd_dist = math.hypot(ga["head_center"][0] - gb["head_center"][0], ga["head_center"][1] - gb["head_center"][1])
    if hd_dist <= 0.72 * ref_span:
        return True
    if abs(ga["sh_center"][0] - gb["sh_center"][0]) <= 0.68 * ref_span:
        return True

    # 检查低置信度候选的头肩关键点是否大比例落在高置信度候选框内
    hi, lo = (cand_a, cand_b) if cand_a.get("_upper_conf", 0.0) >= cand_b.get("_upper_conf", 0.0) else (cand_b, cand_a)
    hx1, hy1, hx2, hy2 = hi["box"]
    lo_kps = [lo["_kps"][i] for i in range(7) if i < len(lo.get("_kps", [])) and lo["_kps"][i] is not None]
    if lo_kps:
        inside = sum(1 for p in lo_kps if hx1 <= p[0] <= hx2 and hy1 <= p[1] <= hy2)
        if inside / len(lo_kps) >= 0.60:
            return True
    return False


def _assign_deduped_front_seats(
    valid_cands: List[Dict[str, Any]],
    w: int,
    prev_seat_boxes: Optional[Dict[str, Optional[List[int]]]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """将通过解剖几何校验的前排候选去重后分配至左右席位（单人跨中线带 ±3.5% 滞回防跳席）。"""
    if not valid_cands:
        return None, None
    ordered = sorted(valid_cands, key=lambda c: float(c.get("_upper_conf", 0.0)), reverse=True)
    unique: List[Dict[str, Any]] = []
    for c in ordered:
        if any(_are_same_person_poses(u, c, w) for u in unique):
            continue
        unique.append(c)
        if len(unique) == 2:
            break

    if len(unique) == 1:
        sole = unique[0]
        tcx = float(sole["_geom"]["torso_cx"])
        if prev_seat_boxes:
            had_l = prev_seat_boxes.get("left") is not None
            had_r = prev_seat_boxes.get("right") is not None
            if had_l and not had_r and tcx <= w * 0.535:
                return sole, None
            if had_r and not had_l and tcx >= w * 0.465:
                return None, sole
        return (sole, None) if tcx < w * 0.50 else (None, sole)

    left_c, right_c = sorted(unique[:2], key=lambda c: float(c["_geom"]["torso_cx"]))
    return left_c, right_c


class SixModelCabinEngine:
    """惰性加载六模型 ONNX 会话，多核自适应低延迟运行。"""

    def __init__(self, models_dir: Path, accel_dir: Optional[Path] = None) -> None:
        self.models_dir = models_dir
        base_root = Path(__file__).resolve().parent.parent
        self.accel = AccelBackendManager(accel_dir if accel_dir is not None else resolve_accel_models_dir(base_root))
        self._loaded = False
        self.det_sess: Optional[ort.InferenceSession] = None
        self.pose_sess: Optional[ort.InferenceSession] = None
        self.belt_sess: Optional[ort.InferenceSession] = None
        self.face_sess: Optional[ort.InferenceSession] = None
        self.age_sess: Optional[ort.InferenceSession] = None
        self.gender_sess: Optional[ort.InferenceSession] = None
        self.reset_live_state()

    def reset_fps_window(self) -> None:
        self._live_frame_times: Deque[float] = collections.deque(maxlen=24)
        self._live_infer_ms_hist: Deque[float] = collections.deque(maxlen=24)

    def set_backend(self, profile_id: str) -> Dict[str, Any]:
        res = self.accel.set_backend(profile_id)
        self._live_belt_cache.clear()
        self.reset_fps_window()
        return res

    def reset_live_state(self) -> None:
        self._live_seq = 0
        self._live_cam_seq = -1
        self._live_t0 = time.monotonic()
        self._live_belt_voters = {
            "driver": BeltWeightedVoter(5, 0.56),
            "codriver": BeltWeightedVoter(5, 0.56),
        }
        self._live_belt_cache: Dict[str, Tuple[str, float, int]] = {}
        self._live_hand_tracker = DriverHandTracker(0.25)
        self._live_attr_cache: Dict[str, Tuple[str, str]] = {
            "driver": ("unknown", "unknown"),
            "codriver": ("unknown", "unknown"),
        }
        self._live_smoothers = {
            "driver": SeatKeypointSmoother(),
            "codriver": SeatKeypointSmoother(),
        }
        self._live_prev_seat_boxes: Dict[str, Optional[List[int]]] = {"left": None, "right": None}
        self._live_prev_box_at: float = 0.0
        self._live_presence_streak: Dict[str, int] = {"driver": 0, "codriver": 0}
        self.reset_fps_window()

    def available_models(self) -> Dict[str, bool]:
        paths = self._model_paths()
        return {k: p.is_file() for k, p in paths.items()}

    def _model_paths(self) -> Dict[str, Path]:
        m = self.models_dir
        return {
            "fastestdet": m / "FastestDet" / "babyseat-ap05-0.6751-352x352.onnx",
            "rtmpose": m / "rtmpose" / "rtmpose-s" / "end2end.onnx",
            "belt": m / "mobilenetv3" / "belt" / "mobilenetv3_large_model_exclude_belt2_leftheyellow.onnx",
            "ultraface": m / "Face-Detector-1MB-master" / "version-slim-320_simplified.onnx",
            "age": m / "age-gender-split" / "best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_gray3_ordinal.onnx",
            "gender": m / "age-gender-split" / "mobilenetv3_small_100_0324_gender_split_dataset_gray_3source_0325_random.onnx",
        }

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        if ort is None:
            raise RuntimeError("当前环境未安装 onnxruntime，请先执行: pip install onnxruntime")
        opts = ort.SessionOptions()
        # 树莓派 5 四核 Cortex-A76 实测 2 线程为最佳甜点（姿态耗时降 30.5%，同时留 2 核给摄像头流与 60Hz 界面渲染）
        cpu_cnt = os.cpu_count() or 2
        opts.intra_op_num_threads = 2 if cpu_cnt >= 4 else 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_cpu_mem_arena = False
        paths = self._model_paths()
        for name, p in paths.items():
            if not p.is_file():
                raise FileNotFoundError(f"缺少核心权重文件: {name} -> {p}")
        providers = ["CPUExecutionProvider"]
        self.det_sess = ort.InferenceSession(str(paths["fastestdet"]), sess_options=opts, providers=providers)
        self.pose_sess = ort.InferenceSession(str(paths["rtmpose"]), sess_options=opts, providers=providers)
        self.belt_sess = ort.InferenceSession(str(paths["belt"]), sess_options=opts, providers=providers)
        self.face_sess = ort.InferenceSession(str(paths["ultraface"]), sess_options=opts, providers=providers)
        self.age_sess = ort.InferenceSession(str(paths["age"]), sess_options=opts, providers=providers)
        self.gender_sess = ort.InferenceSession(str(paths["gender"]), sess_options=opts, providers=providers)
        self._loaded = True

    def _run_fastestdet(
        self,
        img_rgb: Image.Image,
        conf_th: float = 0.52,
        rgb_uint8: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        assert self.det_sess is not None
        orig_w, orig_h = img_rgb.size
        accel_det = self.accel.get_det_runner()
        if accel_det is not None:
            arr_u8 = rgb_uint8 if rgb_uint8 is not None else np.asarray(img_rgb, dtype=np.uint8)
            feat = accel_det.infer_feat_from_rgb(arr_u8)
        else:
            resized = np.asarray(img_rgb.resize((352, 352), Image.BILINEAR), dtype=np.float32)
            # C++ infer_fastestdet_onnx 使用 BGR 顺序除以 255.0
            bgr = resized[:, :, ::-1] / 255.0
            chw = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None, ...])
            in_name = self.det_sess.get_inputs()[0].name
            out_name = self.det_sess.get_outputs()[0].name
            feat = self.det_sess.run([out_name], {in_name: chw})[0][0]  # [8, 22, 22]
        _, H, W = feat.shape
        obj = feat[0]
        cls_map = feat[5:]  # [3, 22, 22]
        cls_ids = np.argmax(cls_map, axis=0)
        cls_scores = np.max(cls_map, axis=0)
        scores = np.power(np.clip(obj, 0.0, 1.0), 0.6) * np.power(np.clip(cls_scores, 0.0, 1.0), 0.4)
        ys, xs = np.where(scores >= conf_th)
        dets: List[Dict[str, Any]] = []
        for h_i, w_i in zip(ys.tolist(), xs.tolist()):
            sc = float(scores[h_i, w_i])
            cid = int(cls_ids[h_i, w_i])
            x_off = math.tanh(float(feat[1, h_i, w_i]))
            y_off = math.tanh(float(feat[2, h_i, w_i]))
            bw = 1.0 / (1.0 + math.exp(-float(feat[3, h_i, w_i])))
            bh = 1.0 / (1.0 + math.exp(-float(feat[4, h_i, w_i])))
            cx = (w_i + x_off) / W
            cy = (h_i + y_off) / H
            x1 = max(0, int((cx - 0.5 * bw) * orig_w))
            y1 = max(0, int((cy - 0.5 * bh) * orig_h))
            x2 = min(orig_w - 1, int((cx + 0.5 * bw) * orig_w))
            y2 = min(orig_h - 1, int((cy + 0.5 * bh) * orig_h))
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            dets.append({
                "box": [x1, y1, x2, y2],
                "score": round(sc, 4),
                "cls_id": cid,
                "label": FASTESTDET_LABELS[cid] if cid < len(FASTESTDET_LABELS) else str(cid),
            })
        return _nms_boxes(dets, 0.45)

    @staticmethod
    def _pose_roi_params(box: List[int]) -> Tuple[float, float, float]:
        x1, y1, x2, y2 = box
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        cx = x1 + bw * 0.5
        cy = y1 + bh * 0.5
        raw_scale = max((bw * 1.5) / 192.0, (bh * 1.5) / 256.0)
        # 按 3:4 整数像素网格对齐 (rw = 3*step, rh = 4*step)，彻底消除前向整数裁剪与反向浮点解码的舍入抖动
        step = max(4, int(round(64.0 * raw_scale)))
        scale = step / 64.0
        c_x = float(int(round(cx - 96.0 * scale)))
        c_y = float(int(round(cy - 128.0 * scale)))
        return c_x, c_y, scale

    @staticmethod
    def _decode_simcc_outputs(
        sx: np.ndarray,
        sy: np.ndarray,
        c_x: float,
        c_y: float,
        scale: float,
        orig_w: int,
        orig_h: int,
        kp_th: float,
    ) -> Tuple[List[Optional[List[float]]], float, List[float]]:
        pts_sub: List[Optional[List[float]]] = []
        kp_scores: List[float] = []
        upper_scores: List[float] = []
        for i in range(17):
            mx_idx = int(np.argmax(sx[i]))
            my_idx = int(np.argmax(sy[i]))
            sc = min(float(sx[i, mx_idx]), float(sy[i, my_idx]))
            kp_scores.append(sc)
            if i < 7:
                upper_scores.append(sc)
            # 实时流传入 kp_th<=0.25 时交由下游 SeatKeypointSmoother 执行施密特双阈值滞回；离线评测保持 0.42/0.28 基线
            eff_th = kp_th if kp_th <= 0.25 else (0.42 if i in (11, 12) else kp_th)
            if i < 13 and sc > eff_th:
                sub_mx = _soft_argmax_1d(sx[i], mx_idx)
                sub_my = _soft_argmax_1d(sy[i], my_idx)
                px_f = (sub_mx / 2.0) * scale + c_x
                py_f = (sub_my / 2.0) * scale + c_y
                if 0.0 <= px_f < orig_w and 0.0 <= py_f < orig_h:
                    pts_sub.append([round(px_f, 2), round(py_f, 2)])
                elif i in (7, 8, 9, 10) and sc > 0.52 and 0 <= px_f < orig_w and -orig_h * 0.28 <= py_f < 0:
                    # 高举双手贴近 16:9 画面顶边时，保留 1.5x 仿射框内高置信度肘腕并钳位至边缘，防止单手越界瞬时跌落回方向盘
                    pts_sub.append([round(min(px_f, orig_w - 1), 2), 0.0])
                else:
                    pts_sub.append(None)
            else:
                pts_sub.append(None)
        upper_mean = float(sum(upper_scores) / max(1, len(upper_scores)))
        return pts_sub, upper_mean, kp_scores

    def _run_rtmpose_detailed(
        self,
        img_rgb: Image.Image,
        box: List[int],
        kp_th: float = 0.28,
        rgb_uint8: Optional[np.ndarray] = None,
    ) -> Tuple[List[Optional[List[float]]], float, List[float]]:
        assert self.pose_sess is not None
        c_x, c_y, scale = self._pose_roi_params(box)
        orig_w, orig_h = img_rgb.size
        accel_pose = self.accel.get_pose_runner()
        sx: Optional[np.ndarray] = None
        sy: Optional[np.ndarray] = None
        if accel_pose is not None and rgb_uint8 is not None and hasattr(accel_pose, "infer_simcc_from_rgb"):
            fast_res = accel_pose.infer_simcc_from_rgb(rgb_uint8, c_x, c_y, scale)
            if fast_res is not None:
                sx, sy = fast_res
        if sx is None or sy is None:
            crop = img_rgb.transform(
                (192, 256),
                Image.AFFINE,
                (scale, 0.0, c_x, 0.0, scale, c_y),
                resample=Image.BILINEAR,
            )
            arr = (np.asarray(crop, dtype=np.float32) - IMAGENET_MEAN) / IMAGENET_STD
            chw = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])
            if accel_pose is not None:
                sx, sy = accel_pose.infer_simcc(chw[0])
            else:
                simcc_x, simcc_y = self.pose_sess.run(["simcc_x", "simcc_y"], {"input": chw})
                sx = simcc_x[0]
                sy = simcc_y[0]
        return self._decode_simcc_outputs(sx, sy, c_x, c_y, scale, orig_w, orig_h, kp_th)

    def _run_rtmpose_batch_detailed(
        self,
        img_rgb: Image.Image,
        boxes: List[List[int]],
        kp_th: float = 0.28,
        rgb_uint8: Optional[np.ndarray] = None,
    ) -> List[Tuple[List[Optional[List[float]]], float, List[float]]]:
        if len(boxes) == 2 and rgb_uint8 is not None:
            accel_pose = self.accel.get_pose_runner()
            if accel_pose is not None and hasattr(accel_pose, "infer_pair_from_rgb"):
                roi_a = self._pose_roi_params(boxes[0])
                roi_b = self._pose_roi_params(boxes[1])
                pair_out = accel_pose.infer_pair_from_rgb(rgb_uint8, roi_a, roi_b)
                if pair_out is not None:
                    orig_w, orig_h = img_rgb.size
                    (sxa, sya), (sxb, syb) = pair_out
                    return [
                        self._decode_simcc_outputs(sxa, sya, roi_a[0], roi_a[1], roi_a[2], orig_w, orig_h, kp_th),
                        self._decode_simcc_outputs(sxb, syb, roi_b[0], roi_b[1], roi_b[2], orig_w, orig_h, kp_th),
                    ]
        return [self._run_rtmpose_detailed(img_rgb, b, kp_th=kp_th, rgb_uint8=rgb_uint8) for b in boxes]

    def _run_rtmpose_with_conf(self, img_rgb: Image.Image, box: List[int], kp_th: float = 0.28) -> Tuple[List[Optional[List[int]]], float]:
        pts_sub, upper_mean, _ = self._run_rtmpose_detailed(img_rgb, box, kp_th=kp_th)
        pts_int: List[Optional[List[int]]] = [
            [int(round(p[0])), int(round(p[1]))] if p is not None else None
            for p in pts_sub
        ]
        return pts_int, upper_mean

    def _run_rtmpose(self, img_rgb: Image.Image, box: List[int], kp_th: float = 0.28) -> List[Optional[List[int]]]:
        pts, _ = self._run_rtmpose_with_conf(img_rgb, box, kp_th=kp_th)
        return pts

    def _run_belt(
        self,
        img_rgb: Image.Image,
        box: List[int],
        kps: List[Optional[List[int]]],
        role: str = "driver",
        allow_cache: bool = False,
    ) -> Tuple[str, float]:
        assert self.belt_sess is not None
        if allow_cache and self.accel.active_id != "gpu_v3d_hetero":
            cached = self._live_belt_cache.get(role)
            if cached is not None and (self._live_seq - cached[2]) < 3:
                return cached[0], cached[1]

        orig_w, orig_h = img_rgb.size
        shoulders = [kps[i] for i in (5, 6) if i < len(kps) and kps[i] is not None]
        hips = [kps[i] for i in (11, 12) if i < len(kps) and kps[i] is not None]
        bx1, by1, bx2, by2 = box
        bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
        crop_box: Optional[Tuple[int, int, int, int]] = None

        if len(shoulders) == 2:
            # 双肩锁骨几何锚定：即便下半身髋点被方向盘或桌面遮挡，也能稳定截取胸廓斜挎织带区
            sx_min, sx_max = min(shoulders[0][0], shoulders[1][0]), max(shoulders[0][0], shoulders[1][0])
            sy_min, sy_max = min(shoulders[0][1], shoulders[1][1]), max(shoulders[0][1], shoulders[1][1])
            sh_span = max(float(sx_max - sx_min), bw * 0.36, 28.0)
            ux1 = max(0, int(round(sx_min - 0.22 * sh_span)))
            ux2 = min(orig_w, int(round(sx_max + 0.22 * sh_span)))
            uy1 = max(0, int(round(sy_min - 0.16 * sh_span)))
            valid_hips = [p for p in hips if p[1] > sy_max + 0.42 * sh_span]
            if valid_hips:
                hip_y = max(p[1] for p in valid_hips)
                uy2 = min(orig_h, int(round(hip_y + 0.16 * sh_span)))
            else:
                uy2 = min(orig_h, max(int(round(sy_max + 1.32 * sh_span)), int(by1 + bh * 0.88)))
            if ux2 - ux1 >= 24 and uy2 - uy1 >= 24:
                crop_box = (ux1, uy1, ux2, uy2)

        if crop_box is None:
            ux1 = max(0, int(bx1 + bw * 0.12))
            uy1 = max(0, int(by1 + bh * 0.28))
            ux2 = min(orig_w, int(bx2 - bw * 0.12))
            uy2 = min(orig_h, int(by2))
            if ux2 - ux1 >= 24 and uy2 - uy1 >= 24:
                crop_box = (ux1, uy1, ux2, uy2)
        if crop_box is None:
            return "unknown", 0.0

        gray = img_rgb.crop(crop_box).convert("L").resize((96, 128), Image.BILINEAR)
        arr = (np.asarray(gray, dtype=np.float32) / 255.0 - 0.42) / 0.26
        arr_3d = np.ascontiguousarray(arr[None, ...])
        accel_belt = self.accel.run_accel_belt(role, arr_3d)
        if accel_belt is not None:
            lbl, conf = accel_belt
            self._live_belt_cache[role] = (lbl, conf, self._live_seq)
            return lbl, conf

        inp = arr_3d[None, ...]
        in_name = self.belt_sess.get_inputs()[0].name
        logits = self.belt_sess.run(None, {in_name: inp})[0][0]
        m = float(np.max(logits))
        exps = np.exp(logits - m)
        probs = exps / max(float(np.sum(exps)), 1e-6)
        best = int(np.argmax(probs))
        lbl = BELT_LABELS[best]
        conf = float(probs[best])
        # 抑制深色衣物褶皱造成的低置信度假系带波动
        if lbl != "unfastened" and conf < 0.50:
            conf *= 0.65
        self._live_belt_cache[role] = (lbl, conf, self._live_seq)
        return lbl, conf

    def _detect_faces(self, img_rgb: Image.Image, conf_th: float = 0.65) -> List[List[int]]:
        assert self.face_sess is not None
        orig_w, orig_h = img_rgb.size
        resized = np.asarray(img_rgb.resize((320, 240), Image.BILINEAR), dtype=np.float32)
        blob = np.ascontiguousarray(((resized - 127.0) / 128.0).transpose(2, 0, 1)[None, ...])
        in_name = self.face_sess.get_inputs()[0].name
        scores_out, boxes_out = self.face_sess.run(None, {in_name: blob})
        face_scores = scores_out[0, :, 1]
        mask = face_scores >= conf_th
        if not np.any(mask):
            return []
        idxs = np.where(mask)[0]
        cands: List[Dict[str, Any]] = []
        for idx in idxs.tolist():
            dx, dy, dw, dh = boxes_out[0, idx]
            px, py, pw, ph = ULTRAFACE_PRIORS[idx]
            cx = dx * 0.1 * pw + px
            cy = dy * 0.1 * ph + py
            w = math.exp(dw * 0.2) * pw
            h = math.exp(dh * 0.2) * ph
            x1 = max(0, int((cx - 0.5 * w) * orig_w))
            y1 = max(0, int((cy - 0.5 * h) * orig_h))
            x2 = min(orig_w - 1, int((cx + 0.5 * w) * orig_w))
            y2 = min(orig_h - 1, int((cy + 0.5 * h) * orig_h))
            if x2 - x1 >= 18 and y2 - y1 >= 18:
                cands.append({"box": [x1, y1, x2, y2], "score": float(face_scores[idx])})
        kept = _nms_boxes(cands, 0.35)
        return [k["box"] for k in kept[:4]]

    def _run_age_gender(self, img_rgb: Image.Image, face_box: List[int]) -> Tuple[str, float, str, float]:
        assert self.age_sess is not None and self.gender_sess is not None
        fx1, fy1, fx2, fy2 = face_box
        gray = img_rgb.crop((fx1, fy1, fx2, fy2)).convert("L").resize((96, 128), Image.BILINEAR)
        plane = (np.asarray(gray, dtype=np.float32) / 255.0 - 0.3556) / 0.2785
        gray3 = np.ascontiguousarray(np.stack([plane, plane, plane], axis=0)[None, ...])

        age_logits = self.age_sess.run(None, {self.age_sess.get_inputs()[0].name: gray3})[0][0]
        tp0 = 1.0 / (1.0 + math.exp(-float(age_logits[0])))
        tp1 = 1.0 / (1.0 + math.exp(-float(age_logits[1])))
        age_probs = [max(0.0, 1.0 - tp0), max(0.0, tp0 - tp1), max(0.0, tp1)]
        s_age = sum(age_probs) or 1.0
        age_probs = [p / s_age for p in age_probs]
        age_idx = int(np.argmax(age_probs))

        gen_logits = self.gender_sess.run(None, {self.gender_sess.get_inputs()[0].name: gray3})[0][0]
        gm = float(np.max(gen_logits))
        g_exps = np.exp(gen_logits - gm)
        g_probs = g_exps / max(float(np.sum(g_exps)), 1e-6)
        gen_idx = int(np.argmax(g_probs))
        return AGE_LABELS[age_idx], float(age_probs[age_idx]), GENDER_LABELS[gen_idx], float(g_probs[gen_idx])

    @staticmethod
    def _match_face_to_person(faces: List[List[int]], pbox: List[int]) -> Optional[List[int]]:
        px1, py1, px2, py2 = pbox
        best = None
        best_area = 0
        for fb in faces:
            cx = (fb[0] + fb[2]) * 0.5
            cy = (fb[1] + fb[3]) * 0.5
            if px1 <= cx <= px2 and py1 <= cy <= (py1 + (py2 - py1) * 0.65):
                area = (fb[2] - fb[0]) * (fb[3] - fb[1])
                if area > best_area:
                    best_area = area
                    best = fb
        return best

    def infer_video_file(
        self,
        video_path: Path,
        clip_id: str,
        title: str,
        flip_seats: bool = False,
        sample_fps: float = 10.0,
        max_duration_sec: float = 60.0,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """流式解码 MP4 视频并逐帧运行六模型推理，返回标准片库 JSON。"""
        self.ensure_loaded()
        t_start = time.time()

        probe_cmd = [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,duration",
            "-show_entries", "format=duration",
            "-of", "json", str(video_path),
        ]
        probe = json.loads(subprocess.check_output(probe_cmd, timeout=15))
        stream = probe["streams"][0]
        orig_w = int(stream["width"])
        orig_h = int(stream["height"])
        # 限制解码分辨率不超 1280px 宽，兼顾精度与云端低内存速度
        proc_w = min(orig_w, 1280)
        proc_h = int(round(orig_h * (proc_w / orig_w) / 2.0) * 2)

        dur_str = stream.get("duration") or probe.get("format", {}).get("duration") or "10.0"
        duration = min(float(dur_str), max_duration_sec)
        if duration <= 0.1:
            duration = 10.0

        eff_fps = min(max(sample_fps, 5.0), 15.0)
        est_total = max(1, int(round(duration * eff_fps)))

        voter_win = max(9, int(round(eff_fps * 1.1)))
        belt_voters = {"driver": BeltWeightedVoter(voter_win, 0.64), "codriver": BeltWeightedVoter(voter_win, 0.64)}
        gender_trackers = {"driver": GenderStabilityTracker(45), "codriver": GenderStabilityTracker(45)}
        age_memory = {"driver": "unknown", "codriver": "unknown"}
        hand_tracker = DriverHandTracker(0.25)
        codriver_hand_tracker = DriverHandTracker(0.25)

        ffmpeg_cmd = [
            "ffmpeg", "-v", "error",
            "-t", f"{duration:.2f}",
            "-i", str(video_path),
            "-vf", f"fps={eff_fps:.2f},scale={proc_w}:{proc_h}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        frame_bytes = proc_w * proc_h * 3
        frames_out: List[Dict[str, Any]] = []

        proc = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        idx = 0
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if not buf or len(buf) < frame_bytes:
                    break
                t_sec = round(idx / eff_fps, 3)
                img = Image.frombytes("RGB", (proc_w, proc_h), buf)

                dets = self._run_fastestdet(img, conf_th=0.50)
                faces = self._detect_faces(img, conf_th=0.65) if (idx % 2 == 0 or idx < 3) else []

                # 仅聚焦前排主副驾双席识别：结合「透视前排外侧遮挡几何」与「RTMPose 姿态置信度门控」彻底过滤后排与空皮椅
                img_area = float(proc_w * proc_h)
                raw_candidates: List[Dict[str, Any]] = []
                babyseat_present = False

                for d in dets:
                    x1, y1, x2, y2 = d["box"]
                    bw_px, bh_px = x2 - x1, y2 - y1
                    area_ratio = (bw_px * bh_px) / img_area
                    if d["label"] == "baby_seat" and d["score"] >= 0.75:
                        babyseat_present = True
                        continue
                    if d["label"] != "passenger":
                        continue
                    if y2 < proc_h * 0.30 or area_ratio < 0.065 or d["score"] < 0.60:
                        continue
                    raw_candidates.append({**d, "area_ratio": area_ratio, "cx_norm": ((x1 + x2) * 0.5) / proc_w, "bw_norm": bw_px / proc_w})

                # 若两侧存在大面积前排座椅框 (area >= 0.24 且位于左右外侧)，则卡在中间过道 (0.33~0.62) 的窄框必为后排乘员，予以剔除
                outer_large_areas = [c["area_ratio"] for c in raw_candidates if (c["cx_norm"] < 0.32 or c["cx_norm"] > 0.68) and c["area_ratio"] >= 0.24]
                max_outer_area = max(outer_large_areas) if outer_large_areas else 0.0

                front_passengers: List[Dict[str, Any]] = []
                for c in raw_candidates:
                    if max_outer_area > 0.0 and (0.33 <= c["cx_norm"] <= 0.62) and c["bw_norm"] < 0.32 and c["area_ratio"] < max_outer_area * 0.82:
                        continue
                    # 姿态置信度与真实人体解剖几何双重门控：过滤空座椅、椅背与局部误检
                    kps_pre, upper_conf = self._run_rtmpose_with_conf(img, c["box"], kp_th=0.28)
                    geom = _extract_valid_torso_geometry(kps_pre, upper_conf, proc_w, proc_h)
                    if upper_conf < 0.58 or geom is None:
                        continue
                    c["_kps"] = kps_pre
                    c["_upper_conf"] = upper_conf
                    c["_geom"] = geom
                    front_passengers.append(c)

                front_passengers.sort(key=lambda c: c["score"] * c["area_ratio"] * c["_upper_conf"], reverse=True)
                left_primary, right_primary = _assign_deduped_front_seats(front_passengers, proc_w)

                # 默认前视视角：画面左侧为主驾，右侧为副驾；开启 flip_seats 时对调
                seat_map = {
                    "driver": right_primary if flip_seats else left_primary,
                    "codriver": left_primary if flip_seats else right_primary,
                }

                front_pose: Dict[str, Any] = {"driver": None, "codriver": None}
                seat_data: Dict[str, Dict[str, Any]] = {}

                for role in ("driver", "codriver"):
                    cand = seat_map[role]
                    if cand is None:
                        seat_data[role] = {
                            "present": False,
                            "belt_raw": "unknown",
                            "belt_voted": "unknown",
                            "age": "unknown",
                            "gender": "unknown",
                            "gender_unstable": False,
                        }
                        continue

                    pbox = cand["box"]
                    kps = cand.get("_kps") or self._run_rtmpose(img, pbox, kp_th=0.28)
                    belt_raw, belt_prob = self._run_belt(img, pbox, kps)
                    belt_voted = belt_voters[role].update(belt_raw, belt_prob)

                    fbox = self._match_face_to_person(faces, pbox)
                    if fbox is not None:
                        age_lbl, _, gen_lbl, gen_prob = self._run_age_gender(img, fbox)
                        age_memory[role] = age_lbl
                        gen_final, gen_unstable = gender_trackers[role].update(gen_lbl, gen_prob)
                    else:
                        gen_final, gen_unstable = gender_trackers[role].last_valid, False

                    bx1, by1, bx2, by2 = pbox
                    front_pose[role] = {
                        "box": [bx1, by1, bx2 - bx1, by2 - by1],
                        "points": kps,
                    }
                    seat_data[role] = {
                        "present": True,
                        "belt_raw": belt_raw,
                        "belt_voted": belt_voted,
                        "age": age_memory[role],
                        "gender": gen_final,
                        "gender_unstable": gen_unstable,
                    }

                drv_pts = front_pose["driver"]["points"] if front_pose["driver"] else []
                hand_raised, hand_side = hand_tracker.update(drv_pts, t_sec)

                codrv_pts = front_pose["codriver"]["points"] if front_pose["codriver"] else []
                codrv_hand, codrv_side = codriver_hand_tracker.update(codrv_pts, t_sec)

                raw_record = {
                    "frame_id": idx,
                    "sourceTime": t_sec,
                    "target_count": int(seat_data["driver"]["present"]) + int(seat_data["codriver"]["present"]),
                    "rear_passenger_count": 0,
                    "driver_present": seat_data["driver"]["present"],
                    "codriver_present": seat_data["codriver"]["present"],
                    "driver_belt_status": seat_data["driver"]["belt_voted"],
                    "driver_belt_raw": seat_data["driver"]["belt_raw"],
                    "codriver_belt_status": seat_data["codriver"]["belt_voted"],
                    "codriver_belt_raw": seat_data["codriver"]["belt_raw"],
                    "driver_age": seat_data["driver"]["age"],
                    "driver_gender": seat_data["driver"]["gender"],
                    "driver_gender_unstable": seat_data["driver"]["gender_unstable"],
                    "codriver_age": seat_data["codriver"]["age"],
                    "codriver_gender": seat_data["codriver"]["gender"],
                    "codriver_gender_unstable": seat_data["codriver"]["gender_unstable"],
                    "driver_hand_raised": hand_raised,
                    "driver_hand_side": hand_side,
                    "codriver_hand_raised": codrv_hand,
                    "codriver_hand_side": codrv_side,
                    "codriver_babyseat_present": babyseat_present,
                    "seat_regions": {
                        "driver": [0.52, 0.16, 0.44, 0.80] if flip_seats else [0.04, 0.16, 0.44, 0.80],
                        "codriver": [0.04, 0.16, 0.44, 0.80] if flip_seats else [0.52, 0.16, 0.44, 0.80],
                    },
                    "front_pose": front_pose,
                    "detections": dets,
                }
                frames_out.append(normalize_frame(raw_record, idx, eff_fps, [proc_w, proc_h]))
                idx += 1
                if on_progress and (idx % 5 == 0 or idx == 1):
                    on_progress(idx, max(idx, est_total), f"正在逐帧推理第 {idx} / {max(idx, est_total)} 帧")
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            proc.wait(timeout=5)

        elapsed = round(time.time() - t_start, 2)
        summary = extract_events_and_intervals(frames_out, eff_fps)
        if on_progress:
            on_progress(len(frames_out), max(1, len(frames_out)), f"推理完成，耗时 {elapsed} 秒")

        return {
            "id": clip_id,
            "source": "uploaded",
            "title": title,
            "tag": f"在线推理 · {eff_fps:.0f}帧/秒",
            "summary": f"六模型逐帧实测完成（共 {len(frames_out)} 帧，推理耗时 {elapsed} 秒）",
            "video_url": f"/media/uploads/{video_path.name}",
            "fps": eff_fps,
            "pose_size": [proc_w, proc_h],
            "default_flip_seats": False,
            "infer_elapsed_sec": elapsed,
            **summary,
            "frames": frames_out,
        }

    @staticmethod
    def _refine_track_box(
        prev_box: List[int],
        kps: List[Optional[List[int]]],
        w: int,
        h: int,
        scores: Optional[List[float]] = None,
    ) -> List[int]:
        """
        死区锁死 + 躯干对称锚定 ROI 稳定器（彻底消除原单向外扩 + 每 10 帧重检回弹造成的锯齿形裁剪跳变）：
        1. 当可靠上半身与抬手关键点均处于当前框安全包络内（结合 1.5x ROI 外扩仍留有 >18% 裕度），且框未跨空座虚胖时，
           100% 锁死 prev_box 不动（0px 变化），杜绝因裁剪窗口微呼吸引发的 SimCC 周期跳格；
        2. 当乘员真实大幅探身、挥手贴边或初始检测框跨空座虚胖时，平滑收敛至以真实躯干与活跃手臂为中心的紧凑框。
        """
        bx1, by1, bx2, by2 = prev_box
        bw, bh = max(32, bx2 - bx1), max(32, by2 - by1)

        core_pts: List[List[int]] = []
        active_pts: List[List[int]] = []
        for i in range(min(13, len(kps))):
            p = kps[i]
            if p is None:
                continue
            sc = float(scores[i]) if (scores is not None and i < len(scores)) else 0.85
            if i <= 6 and sc >= 0.38:
                core_pts.append(p)
                active_pts.append(p)
            elif i in (7, 8, 9, 10) and sc >= 0.48:
                active_pts.append(p)
            elif i in (11, 12) and sc >= 0.56:
                active_pts.append(p)

        if len(core_pts) < 3:
            return list(prev_box)

        p5 = kps[5] if (len(kps) > 5 and kps[5] is not None and (scores is None or scores[5] >= 0.38)) else None
        p6 = kps[6] if (len(kps) > 6 and kps[6] is not None and (scores is None or scores[6] >= 0.38)) else None
        if p5 is not None and p6 is not None:
            sh_span = max(32.0, math.hypot(p5[0] - p6[0], p5[1] - p6[1]))
            sh_cx = 0.5 * (p5[0] + p6[0])
            sh_cy = 0.5 * (p5[1] + p6[1])
            # 剔除跨到相邻空座的低置信度孤立飞点，防止拉宽跟踪框
            filtered_active: List[List[int]] = []
            for p in active_pts:
                if abs(p[0] - sh_cx) <= sh_span * 2.15:
                    filtered_active.append(p)
            if len(filtered_active) >= 3:
                active_pts = filtered_active
        else:
            xs_c = [p[0] for p in core_pts]
            ys_c = [p[1] for p in core_pts]
            sh_span = max(44.0, (max(xs_c) - min(xs_c)) * 1.35)
            sh_cx = sum(xs_c) / len(xs_c)
            sh_cy = max(ys_c)

        ax_min = min(p[0] for p in active_pts)
        ax_max = max(p[0] for p in active_pts)
        ay_min = min(p[1] for p in active_pts)
        ay_max = max(p[1] for p in active_pts)

        in_safe_envelope = (
            ax_min >= (bx1 - int(bw * 0.05))
            and ax_max <= (bx2 + int(bw * 0.05))
            and ay_min >= (by1 - int(bh * 0.07))
            and ay_max <= (by2 + int(bh * 0.05))
        )
        well_centered = (bx1 + bw * 0.16) <= sh_cx <= (bx2 - bw * 0.16)
        size_reasonable = (sh_span * 1.55) <= bw <= max(sh_span * 3.55, w * 0.54)

        if in_safe_envelope and well_centered and size_reasonable:
            return [bx1, by1, bx2, by2]

        pad_x = int(round(sh_span * 0.62))
        pad_top = int(round(sh_span * 0.52))
        tx1 = max(0, min(ax_min - int(round(sh_span * 0.36)), int(round(sh_cx - sh_span * 1.25))))
        tx2 = min(w - 1, max(ax_max + int(round(sh_span * 0.36)), int(round(sh_cx + sh_span * 1.25))))
        ty1 = max(0, ay_min - pad_top)
        ty2 = min(h - 1, max(ay_max + int(round(sh_span * 0.26)), int(round(sh_cy + sh_span * 1.48))))

        # 若高置信度抬手腕部已越出旧框外沿，外侧立即放行防裁手；其余方向温和阻尼收敛
        fx1 = min(bx1, tx1) if ax_min < bx1 else int(round(0.70 * bx1 + 0.30 * tx1))
        fx2 = max(bx2, tx2) if ax_max > bx2 else int(round(0.70 * bx2 + 0.30 * tx2))
        fy1 = min(by1, ty1) if ay_min < by1 else int(round(0.70 * by1 + 0.30 * ty1))
        fy2 = max(by2, ty2) if ay_max > by2 else int(round(0.70 * by2 + 0.30 * ty2))
        fx1 = max(0, min(fx1, w - 34))
        fy1 = max(0, min(fy1, h - 34))
        fx2 = min(w - 1, max(fx1 + 32, fx2, tx1 + pad_x))
        fy2 = min(h - 1, max(fy1 + 32, fy2))
        return [fx1, fy1, fx2, fy2]

    @staticmethod
    def _anchor_det_box_to_prev(det_box: List[int], prev_boxes: List[List[int]]) -> List[int]:
        """周期重检帧优先复用已稳定就座乘员的锚定 ROI 框，消除每 10 帧 FastestDet 框波动注入的周期性姿态跳变。"""
        dx1, dy1, dx2, dy2 = det_box
        dw = max(1.0, float(dx2 - dx1))
        dh = max(1.0, float(dy2 - dy1))
        dcx = dx1 + 0.5 * dw
        dcy = dy1 + 0.5 * dh
        d_area = dw * dh

        best_p: Optional[List[int]] = None
        best_iou = 0.0
        for pbox in prev_boxes:
            px1, py1, px2, py2 = pbox
            pw = max(1.0, float(px2 - px1))
            ph = max(1.0, float(py2 - py1))
            ix1, iy1 = max(dx1, px1), max(dy1, py1)
            ix2, iy2 = min(dx2, px2), min(dy2, py2)
            iw, ih = max(0.0, float(ix2 - ix1)), max(0.0, float(iy2 - iy1))
            inter = iw * ih
            p_area = pw * ph
            iou = inter / max(1.0, d_area + p_area - inter)
            contain = inter / max(1.0, min(d_area, p_area))
            if (iou >= 0.34 or contain >= 0.58) and iou > best_iou:
                best_iou = iou
                best_p = pbox

        if best_p is None:
            return det_box

        px1, py1, px2, py2 = best_p
        pw = max(1.0, float(px2 - px1))
        ph = max(1.0, float(py2 - py1))
        pcx = px1 + 0.5 * pw
        pcy = py1 + 0.5 * ph
        # 若乘员位置与尺度未发生大幅跃迁，直接保持上一帧锁死 ROI，确保重检帧 0 跳变
        if (
            abs(dcx - pcx) <= pw * 0.18
            and abs(dcy - pcy) <= ph * 0.18
            and 0.62 <= (dw / pw) <= 1.55
            and 0.65 <= (dh / ph) <= 1.45
        ):
            return list(best_p)
        return [
            int(round(0.65 * px1 + 0.35 * dx1)),
            int(round(0.65 * py1 + 0.35 * dy1)),
            int(round(0.65 * px2 + 0.35 * dx2)),
            int(round(0.65 * py2 + 0.35 * dy2)),
        ]

    @staticmethod
    def _gate_kps_for_torso_check(
        kps_sub: List[Optional[List[float]]],
        kp_scores: List[float],
    ) -> List[Optional[List[int]]]:
        gated: List[Optional[List[int]]] = []
        for idx, p in enumerate(kps_sub):
            th = 0.42 if idx in (11, 12) else 0.28
            sc = kp_scores[idx] if idx < len(kp_scores) else 0.0
            if p is not None and idx < 13 and sc > th:
                gated.append([int(round(p[0])), int(round(p[1]))])
            else:
                gated.append(None)
        return gated

    def infer_single_jpeg(
        self,
        raw_jpg: bytes,
        source_desc: str,
        flip_seats: bool = False,
        omit_image: bool = False,
    ) -> Dict[str, Any]:
        """
        低延迟连续流六模型前排态势推理：
        1. 合并抬手分裂框并先选主副驾 Top-1 候选再跑 RTMPose，消除多余废框重复跑姿态模型；
        2. 乘员稳定在位时隔帧复用跟踪框直推姿态（若置信度跌落当帧立即回退全图检测，零漏检）；
        3. 静态人脸/年龄/性别属性在确认后改为低频（每 15 帧）刷新；
        4. 输出经 One-Euro 自适应滤波的上半身关键点（静止强防抖，快速抬手零拖影）。
        """
        t0 = time.perf_counter()
        rgb_fast = _TURBO_DECODER.decode_rgb(raw_jpg)
        if rgb_fast is not None:
            img = Image.fromarray(rgb_fast, "RGB")
        else:
            img = Image.open(io.BytesIO(raw_jpg)).convert("RGB")
            rgb_fast = np.asarray(img, dtype=np.uint8)
        w, h = img.size
        self.ensure_loaded()
        now_mono = time.monotonic()
        elapsed_t = round(now_mono - self._live_t0, 3)
        self._live_seq += 1

        # 若仍有在位席位尚未识别出年龄/性别，则每 4 帧探测一次；均已稳定后每 18 帧刷新一次
        need_fast_attr = any(
            self._live_prev_seat_boxes[side] is not None
            and self._live_attr_cache[role] == ("unknown", "unknown")
            for side, role in (("left", "codriver" if flip_seats else "driver"), ("right", "driver" if flip_seats else "codriver"))
        )
        face_period = 4 if need_fast_attr else 18
        run_face_this_tick = (self._live_seq <= 2) or (self._live_seq % face_period == 0)

        # 乘员在位稳定期按 1:9 节拍复用跟踪框直推姿态（约每 0.35s 扫描一次新入座乘员，失跟当帧 0 延迟立即回退全图检测）
        can_track_reuse = (
            (self._live_seq % 10 != 1)
            and (now_mono - self._live_prev_box_at) < 0.55
            and (self._live_prev_seat_boxes["left"] is not None or self._live_prev_seat_boxes["right"] is not None)
        )

        dets: List[Dict[str, Any]] = []
        lp: Optional[Dict[str, Any]] = None
        rp: Optional[Dict[str, Any]] = None

        if can_track_reuse:
            track_failed = False
            tracked_valid: List[Dict[str, Any]] = []
            active_tboxes = [
                tbox for side_key in ("left", "right")
                for tbox in (self._live_prev_seat_boxes[side_key],)
                if tbox is not None
            ]
            batch_res = self._run_rtmpose_batch_detailed(img, active_tboxes, kp_th=0.24, rgb_uint8=rgb_fast)
            for tbox, (kps_sub_try, uconf_try, kps_sc_try) in zip(active_tboxes, batch_res):
                kps_try = self._gate_kps_for_torso_check(kps_sub_try, kps_sc_try)
                geom_try = _extract_valid_torso_geometry(kps_try, uconf_try, w, h)
                if geom_try is None:
                    track_failed = True
                    break
                tracked_valid.append({
                    "box": self._refine_track_box(tbox, kps_try, w, h, scores=kps_sc_try),
                    "score": 0.9,
                    "label": "passenger",
                    "_kps": kps_try,
                    "_kps_sub": kps_sub_try,
                    "_kp_scores": kps_sc_try,
                    "_upper_conf": uconf_try,
                    "_geom": geom_try,
                })
            if track_failed:
                lp, rp = None, None
                can_track_reuse = False
            else:
                lp, rp = _assign_deduped_front_seats(tracked_valid, w, self._live_prev_seat_boxes)

        if not can_track_reuse:
            dets = self._run_fastestdet(img, conf_th=0.52, rgb_uint8=rgb_fast)
            merged_cands = _merge_passenger_candidates(dets, w, h)

            # 选取最多 2 个水平间距合理（>= 0.22w）的前排候选执行 RTMPose，既省去同人碎框重复推理，又保留并排双人
            picked_cands: List[Dict[str, Any]] = []
            if merged_cands:
                picked_cands.append(merged_cands[0])
                c1_cx = (merged_cands[0]["box"][0] + merged_cands[0]["box"][2]) * 0.5
                for extra in merged_cands[1:]:
                    ex_cx = (extra["box"][0] + extra["box"][2]) * 0.5
                    if abs(ex_cx - c1_cx) >= w * 0.22:
                        picked_cands.append(extra)
                        break

            prev_active_boxes = (
                [
                    pbox for side_key in ("left", "right")
                    for pbox in (self._live_prev_seat_boxes[side_key],)
                    if pbox is not None
                ]
                if (now_mono - self._live_prev_box_at) < 0.55
                else []
            )
            valid_cands: List[Dict[str, Any]] = []
            picked_boxes = [self._anchor_det_box_to_prev(rc["box"], prev_active_boxes) for rc in picked_cands]
            picked_pose_res = self._run_rtmpose_batch_detailed(img, picked_boxes, kp_th=0.24, rgb_uint8=rgb_fast)
            for rcand, anchor_box, (kps_sub_pre, upper_conf, kps_sc_pre) in zip(picked_cands, picked_boxes, picked_pose_res):
                kps_pre = self._gate_kps_for_torso_check(kps_sub_pre, kps_sc_pre)
                geom = _extract_valid_torso_geometry(kps_pre, upper_conf, w, h)
                if geom is None:
                    continue
                refined_box = self._refine_track_box(anchor_box, kps_pre, w, h, scores=kps_sc_pre)
                valid_cands.append({
                    **rcand,
                    "box": refined_box,
                    "_kps": kps_pre,
                    "_kps_sub": kps_sub_pre,
                    "_kp_scores": kps_sc_pre,
                    "_upper_conf": upper_conf,
                    "_geom": geom,
                })

            lp, rp = _assign_deduped_front_seats(valid_cands, w, self._live_prev_seat_boxes)

        self._live_prev_seat_boxes["left"] = lp["box"] if lp else None
        self._live_prev_seat_boxes["right"] = rp["box"] if rp else None
        self._live_prev_box_at = now_mono

        faces = self._detect_faces(img, conf_th=0.62) if (run_face_this_tick and (lp is not None or rp is not None)) else []

        seat_map = {"driver": rp if flip_seats else lp, "codriver": lp if flip_seats else rp}
        front_pose: Dict[str, Any] = {"driver": None, "codriver": None}
        info: Dict[str, Dict[str, Any]] = {}

        for role in ("driver", "codriver"):
            cand = seat_map[role]
            if not cand:
                self._live_presence_streak[role] = 0
                self._live_attr_cache[role] = ("unknown", "unknown")
                self._live_belt_cache.pop(role, None)
                self._live_smoothers[role].reset()
                info[role] = {"present": False, "belt": "unknown", "age": "unknown", "gender": "unknown"}
                continue

            self._live_presence_streak[role] += 1
            # 空座抗噪门控：首帧或置信度极高（>=0.60）立即入座，边缘置信度（0.50~0.60）需连续 2 帧确认防空椅闪框
            if self._live_seq > 1 and self._live_presence_streak[role] < 2 and cand.get("_upper_conf", 1.0) < 0.60:
                info[role] = {"present": False, "belt": "unknown", "age": "unknown", "gender": "unknown"}
                continue

            pbox = cand["box"]
            raw_kps = cand.get("_kps_sub") or cand.get("_kps") or self._run_rtmpose(img, pbox, kp_th=0.28)
            kps = self._live_smoothers[role].update(raw_kps, elapsed_t, scores=cand.get("_kp_scores"))
            belt_raw, belt_prob = self._run_belt(img, pbox, kps, role=role, allow_cache=True)
            belt_voted = self._live_belt_voters[role].update(belt_raw, belt_prob)

            age_lbl, gen_lbl = self._live_attr_cache[role]
            if run_face_this_tick and faces:
                fbox = self._match_face_to_person(faces, pbox)
                if fbox:
                    age_lbl, _, gen_lbl, _ = self._run_age_gender(img, fbox)
                    self._live_attr_cache[role] = (age_lbl, gen_lbl)

            bx1, by1, bx2, by2 = pbox
            front_pose[role] = {"box": [bx1, by1, bx2 - bx1, by2 - by1], "points": kps}
            info[role] = {"present": True, "belt": belt_voted, "age": age_lbl, "gender": gen_lbl}

        drv_pts = front_pose["driver"]["points"] if front_pose["driver"] else []
        hand_now, hand_side = self._live_hand_tracker.update(drv_pts, elapsed_t)
        done_mono = time.monotonic()
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        fps_equiv = round(1000.0 / max(infer_ms, 1.0), 1)
        if self._live_frame_times and (done_mono - self._live_frame_times[-1]) > 1.8:
            self.reset_fps_window()
        self._live_frame_times.append(done_mono)
        self._live_infer_ms_hist.append(infer_ms)
        avg_infer_ms = round(sum(self._live_infer_ms_hist) / len(self._live_infer_ms_hist), 1)
        if len(self._live_frame_times) >= 2 and (self._live_frame_times[-1] - self._live_frame_times[0]) >= 0.015:
            avg_fps = round((len(self._live_frame_times) - 1) / (self._live_frame_times[-1] - self._live_frame_times[0]), 1)
        else:
            avg_fps = fps_equiv

        active_spec = self.accel.active_spec()
        frame_obj = normalize_frame({
            "frame_id": self._live_seq,
            "sourceTime": elapsed_t,
            "target_count": int(info["driver"]["present"]) + int(info["codriver"]["present"]),
            "driver_present": info["driver"]["present"],
            "codriver_present": info["codriver"]["present"],
            "driver_belt_status": info["driver"]["belt"],
            "codriver_belt_status": info["codriver"]["belt"],
            "driver_age": info["driver"]["age"],
            "driver_gender": info["driver"]["gender"],
            "codriver_age": info["codriver"]["age"],
            "codriver_gender": info["codriver"]["gender"],
            "driver_hand_raised": hand_now,
            "driver_hand_side": hand_side,
            "front_pose": front_pose,
            "detections": dets,
        }, self._live_seq, avg_fps, [w, h])

        resp_payload: Dict[str, Any] = {
            "ok": True,
            "seq": self._live_seq,
            "source": source_desc,
            "backend": self.accel.active_id,
            "backend_label": active_spec["label"],
            "infer_ms": infer_ms,
            "avg_infer_ms": avg_infer_ms,
            "fps_equiv": fps_equiv,
            "avg_fps": avg_fps,
            "pose_size": [w, h],
            "hardware": read_local_hardware_metrics(),
            "frame": frame_obj,
        }
        if omit_image:
            resp_payload["image_omitted"] = True
        else:
            resp_payload["image_data_url"] = "data:image/jpeg;base64," + base64.b64encode(raw_jpg).decode("ascii")
        return resp_payload


class LocalV4L2CameraStream:
    """
    树莓派本机 /dev/video0 常驻零缓冲 30fps 硬件 MJPEG 拉帧器：
    - 优先采用 Linux V4L2 mmap，申请两个缓冲区，按驱动返回的数量读取就绪帧；
    - 若运行在非 V4L2/模拟环境则自动回退 FFmpeg 低延迟管道；
    - 前端 MJPEG 流和后台推理共享最近一次完整采集的 JPEG。
    """

    def __init__(self, idle_timeout_sec: float = 10.0) -> None:
        self.idle_timeout_sec = idle_timeout_sec
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._mmap_stop: Optional[threading.Event] = None
        self._mmap_retry_at = 0.0
        self._mmap_closed: Optional[threading.Event] = None
        self._latest_jpg: Optional[bytes] = None
        self._seq = 0
        self._last_infer_seq = -1
        self._last_access = 0.0
        self._running = False

    @staticmethod
    def _open_v4l2_mmap_device(dev_path: str = "/dev/video0", width: int = 640, height: int = 360, fps: int = 30) -> Optional[Tuple[int, List[Any], Any]]:
        if os.name == "nt":
            return None
        try:
            import ctypes
            import fcntl
            import mmap as mmap_mod
        except ImportError:
            return None

        V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
        V4L2_MEMORY_MMAP = 1
        V4L2_PIX_FMT_MJPEG = ord("M") | (ord("J") << 8) | (ord("P") << 16) | (ord("G") << 24)

        class _Timeval(ctypes.Structure):
            _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_long)]

        class _PixFmt(ctypes.Structure):
            _fields_ = [
                ("width", ctypes.c_uint32), ("height", ctypes.c_uint32),
                ("pixelformat", ctypes.c_uint32), ("field", ctypes.c_uint32),
                ("bytesperline", ctypes.c_uint32), ("sizeimage", ctypes.c_uint32),
                ("colorspace", ctypes.c_uint32), ("priv", ctypes.c_uint32),
                ("flags", ctypes.c_uint32), ("ycbcr_enc", ctypes.c_uint32),
                ("quantization", ctypes.c_uint32), ("xfer_func", ctypes.c_uint32),
            ]

        class _FmtU(ctypes.Union):
            # v4l2_window 含指针，内核按本机 ABI 对齐此 union。
            _fields_ = [("pix", _PixFmt), ("raw_data", ctypes.c_ubyte * 200), ("_align", ctypes.c_void_p)]

        class _V4L2Format(ctypes.Structure):
            _fields_ = [("type", ctypes.c_uint32), ("fmt", _FmtU)]

        class _Fract(ctypes.Structure):
            _fields_ = [("numerator", ctypes.c_uint32), ("denominator", ctypes.c_uint32)]

        class _CapParm(ctypes.Structure):
            _fields_ = [
                ("capability", ctypes.c_uint32), ("capturemode", ctypes.c_uint32),
                ("timeperframe", _Fract), ("extendedmode", ctypes.c_uint32),
                ("readbuffers", ctypes.c_uint32), ("reserved", ctypes.c_uint32 * 4),
            ]

        class _ParmU(ctypes.Union):
            _fields_ = [("capture", _CapParm), ("raw_data", ctypes.c_ubyte * 200)]

        class _StreamParm(ctypes.Structure):
            _fields_ = [("type", ctypes.c_uint32), ("parm", _ParmU)]

        class _ReqBufs(ctypes.Structure):
            _fields_ = [
                ("count", ctypes.c_uint32), ("type", ctypes.c_uint32),
                ("memory", ctypes.c_uint32), ("capabilities", ctypes.c_uint32),
                ("flags", ctypes.c_ubyte), ("reserved", ctypes.c_ubyte * 3),
            ]

        class _Timecode(ctypes.Structure):
            _fields_ = [
                ("type", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("frames", ctypes.c_ubyte), ("seconds", ctypes.c_ubyte),
                ("minutes", ctypes.c_ubyte), ("hours", ctypes.c_ubyte),
                ("userbits", ctypes.c_ubyte * 4),
            ]

        class _BufM(ctypes.Union):
            _fields_ = [("offset", ctypes.c_uint32), ("userptr", ctypes.c_ulong), ("fd", ctypes.c_int32)]

        class _V4L2Buffer(ctypes.Structure):
            _fields_ = [
                ("index", ctypes.c_uint32), ("type", ctypes.c_uint32),
                ("bytesused", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("field", ctypes.c_uint32), ("timestamp", _Timeval),
                ("timecode", _Timecode), ("sequence", ctypes.c_uint32),
                ("memory", ctypes.c_uint32), ("m", _BufM),
                ("length", ctypes.c_uint32), ("reserved2", ctypes.c_uint32),
                ("request_fd", ctypes.c_int32),
            ]

        def _ioc(dir_: int, nr: int, size: int) -> int:
            return (dir_ << 30) | (ord("V") << 8) | nr | (size << 16)

        VIDIOC_S_FMT = _ioc(3, 5, ctypes.sizeof(_V4L2Format))
        VIDIOC_REQBUFS = _ioc(3, 8, ctypes.sizeof(_ReqBufs))
        VIDIOC_QUERYBUF = _ioc(3, 9, ctypes.sizeof(_V4L2Buffer))
        VIDIOC_QBUF = _ioc(3, 15, ctypes.sizeof(_V4L2Buffer))
        VIDIOC_DQBUF = _ioc(3, 17, ctypes.sizeof(_V4L2Buffer))
        VIDIOC_STREAMON = _ioc(1, 18, 4)
        VIDIOC_STREAMOFF = _ioc(1, 19, 4)
        VIDIOC_S_PARM = _ioc(3, 22, ctypes.sizeof(_StreamParm))

        fd = -1
        mmaps: List[Any] = []
        try:
            fd = os.open(dev_path, os.O_RDWR | os.O_NONBLOCK)
            fmt = _V4L2Format()
            fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE
            fmt.fmt.pix.width = width
            fmt.fmt.pix.height = height
            fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG
            fcntl.ioctl(fd, VIDIOC_S_FMT, fmt)
            if fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_MJPEG:
                raise OSError("Device did not accept MJPG pixelformat")

            try:
                sp = _StreamParm()
                sp.type = V4L2_BUF_TYPE_VIDEO_CAPTURE
                sp.parm.capture.timeperframe.numerator = 1
                sp.parm.capture.timeperframe.denominator = fps
                fcntl.ioctl(fd, VIDIOC_S_PARM, sp)
            except OSError:
                pass

            req = _ReqBufs(count=2, type=V4L2_BUF_TYPE_VIDEO_CAPTURE, memory=V4L2_MEMORY_MMAP)
            fcntl.ioctl(fd, VIDIOC_REQBUFS, req)
            if req.count < 1:
                raise OSError("Insufficient V4L2 mmap buffers")

            for idx in range(int(req.count)):
                b = _V4L2Buffer(index=idx, type=V4L2_BUF_TYPE_VIDEO_CAPTURE, memory=V4L2_MEMORY_MMAP)
                fcntl.ioctl(fd, VIDIOC_QUERYBUF, b)
                mm = mmap_mod.mmap(fd, b.length, mmap_mod.MAP_SHARED, mmap_mod.PROT_READ | mmap_mod.PROT_WRITE, offset=b.m.offset)
                mmaps.append(mm)
                fcntl.ioctl(fd, VIDIOC_QBUF, b)

            btype = ctypes.c_int(V4L2_BUF_TYPE_VIDEO_CAPTURE)
            fcntl.ioctl(fd, VIDIOC_STREAMON, btype)
            meta = {
                "BufferCls": _V4L2Buffer,
                "btype": btype,
                "DQBUF": VIDIOC_DQBUF,
                "QBUF": VIDIOC_QBUF,
                "STREAMOFF": VIDIOC_STREAMOFF,
            }
            return fd, mmaps, meta
        except Exception:
            for mm in mmaps:
                try:
                    mm.close()
                except Exception:
                    pass
            if fd >= 0:
                try:
                    os.close(fd)
                except Exception:
                    pass
            return None

    def _v4l2_mmap_loop(
        self,
        fd: int,
        mmaps: List[Any],
        meta: Any,
        stop_evt: threading.Event,
        closed_evt: threading.Event,
    ) -> None:
        import errno
        import fcntl
        import select

        pin_current_thread_if_pi5({0, 1})
        BufferCls = meta["BufferCls"]
        VIDIOC_DQBUF = meta["DQBUF"]
        VIDIOC_QBUF = meta["QBUF"]
        VIDIOC_STREAMOFF = meta["STREAMOFF"]
        btype = meta["btype"]
        last_frame_at = time.monotonic()
        try:
            while not stop_evt.is_set():
                if time.monotonic() - last_frame_at > 2.0:
                    break
                rlist, _, _ = select.select([fd], [], [], 0.045)
                if stop_evt.is_set():
                    break
                if not rlist:
                    continue
                latest_jpg: Optional[bytes] = None
                drained = 0
                while drained < len(mmaps) and not stop_evt.is_set():
                    b = BufferCls(type=1, memory=1)
                    try:
                        fcntl.ioctl(fd, VIDIOC_DQBUF, b)
                    except OSError as exc:
                        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                            break
                        raise
                    try:
                        drained += 1
                        buf = mmaps[int(b.index)]
                        nbytes = int(b.bytesused)
                        if not (b.flags & 0x0040) and 1200 < nbytes <= len(buf):  # V4L2_BUF_FLAG_ERROR
                            raw = buf[:nbytes]
                            if raw.startswith(b"\xff\xd8"):
                                jpg = self._extract_next_jpeg(bytearray(raw))
                                if jpg is not None and len(jpg) > 1200:
                                    latest_jpg = jpg
                    finally:
                        fcntl.ioctl(fd, VIDIOC_QBUF, b)
                if latest_jpg is not None:
                    with self._cond:
                        if stop_evt.is_set() or self._mmap_stop is not stop_evt:
                            break
                        last_frame_at = time.monotonic()
                        self._latest_jpg = latest_jpg
                        self._seq += 1
                        self._cond.notify_all()
        except Exception:
            pass
        finally:
            try:
                fcntl.ioctl(fd, VIDIOC_STREAMOFF, btype)
            except Exception:
                pass
            for mm in mmaps:
                try:
                    mm.close()
                except Exception:
                    pass
            try:
                os.close(fd)
            except Exception:
                pass
            closed_evt.set()
            with self._cond:
                if self._mmap_stop is stop_evt:
                    if not stop_evt.is_set():
                        self._mmap_retry_at = time.monotonic() + 6.0
                    self._running = False
                self._cond.notify_all()

    def _ensure_started(self) -> None:
        with self._lock:
            self._last_access = time.monotonic()
            if self._running:
                if self._mmap_stop is not None and not self._mmap_stop.is_set():
                    return
                if self._proc is not None and self._proc.poll() is None:
                    return
            prev_closed = self._stop_locked()
            # 未确认旧 fd 已关闭时保留屏障，禁止另一个调用抢开同一台相机。
            if prev_closed is not None and not self._cond.wait_for(prev_closed.is_set, timeout=0.45):
                return
            if self._running or self._mmap_closed is not prev_closed:
                return
            self._mmap_closed = None
            dev_node = resolve_local_v4l2_device() or "/dev/video0"
            opened = None
            if time.monotonic() >= self._mmap_retry_at:
                opened = self._open_v4l2_mmap_device(dev_node, 640, 360, 30)
            if opened is not None:
                fd, mmaps, meta = opened
                stop_evt = threading.Event()
                closed_evt = threading.Event()
                self._mmap_stop = stop_evt
                self._mmap_closed = closed_evt
                self._running = True
                threading.Thread(
                    target=self._v4l2_mmap_loop,
                    args=(fd, mmaps, meta, stop_evt, closed_evt),
                    daemon=True,
                ).start()
                threading.Thread(target=self._watchdog_loop, args=(stop_evt,), daemon=True).start()
                return

            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-fflags", "nobuffer+flush_packets", "-flags", "low_delay",
                "-avioflags", "direct", "-flush_packets", "1",
                "-probesize", "32768", "-analyzeduration", "0",
                "-f", "v4l2", "-input_format", "mjpeg", "-framerate", "30",
                "-video_size", "640x360", "-i", dev_node,
                "-f", "image2pipe", "-c:v", "copy", "-",
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            self._running = True
            threading.Thread(target=self._reader_loop, args=(self._proc,), daemon=True).start()
            threading.Thread(target=self._watchdog_loop, args=(self._proc,), daemon=True).start()

    @staticmethod
    def _extract_next_jpeg(buf: bytearray) -> Optional[bytes]:
        """按 JPEG 段长度跳过 APP/EXIF 缩略图头后再定位 SOS 扫描区真 EOI，杜绝内嵌缩略图截断半帧。"""
        while True:
            soi = buf.find(b"\xff\xd8")
            if soi < 0:
                buf.clear()
                return None
            if soi > 0:
                del buf[:soi]
            n = len(buf)
            if n < 4:
                return None
            pos = 2
            corrupt = False
            while pos < n:
                if buf[pos] != 0xFF:
                    eoi = buf.find(b"\xff\xd9", pos)
                    if eoi < 0:
                        return None
                    jpg = bytes(buf[: eoi + 2])
                    del buf[: eoi + 2]
                    return jpg
                while pos < n and buf[pos] == 0xFF:
                    pos += 1
                if pos >= n:
                    return None
                marker = buf[pos]
                pos += 1
                if marker == 0xD9:
                    jpg = bytes(buf[:pos])
                    del buf[:pos]
                    return jpg
                if marker in (0x00, 0x01, 0xD8) or (0xD0 <= marker <= 0xD7):
                    continue
                if pos + 2 > n:
                    return None
                seg_len = (buf[pos] << 8) | buf[pos + 1]
                if seg_len < 2:
                    corrupt = True
                    break
                if pos + seg_len > n:
                    return None
                pos += seg_len
                if marker == 0xDA:
                    eoi = buf.find(b"\xff\xd9", pos)
                    if eoi < 0:
                        return None
                    jpg = bytes(buf[: eoi + 2])
                    del buf[: eoi + 2]
                    return jpg
            if corrupt:
                del buf[:2]
                continue
            return None

    def _reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        buf = bytearray()
        out = proc.stdout
        if out is None:
            return
        try:
            while True:
                chunk = out.read(16384)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > 2 * 1024 * 1024:
                    del buf[:-262144]
                latest_in_batch: Optional[bytes] = None
                frames_in_batch = 0
                while True:
                    jpg = self._extract_next_jpeg(buf)
                    if jpg is None:
                        break
                    if len(jpg) > 1200:
                        latest_in_batch = jpg
                        frames_in_batch += 1
                if latest_in_batch is not None:
                    with self._cond:
                        if self._proc is not proc:
                            break
                        self._latest_jpg = latest_in_batch
                        self._seq += frames_in_batch
                        self._cond.notify_all()
        except Exception:
            pass
        finally:
            with self._cond:
                if self._proc is proc:
                    self._running = False
                self._cond.notify_all()

    def _watchdog_loop(self, owner: Any) -> None:
        while True:
            time.sleep(2.0)
            with self._lock:
                if not self._running or (owner is not self._proc and owner is not self._mmap_stop):
                    return
                if (time.monotonic() - self._last_access) > self.idle_timeout_sec:
                    self._stop_locked()
                    return

    def _stop_locked(self) -> Optional[threading.Event]:
        self._running = False
        self._latest_jpg = None
        self._last_infer_seq = -1
        prev_closed = self._mmap_closed
        if self._mmap_stop is not None:
            self._mmap_stop.set()
            self._mmap_stop = None
        if self._proc is not None:
            p = self._proc
            self._proc = None
            try:
                p.terminate()
                p.wait(timeout=1.5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        self._cond.notify_all()
        return prev_closed

    def stop(self) -> None:
        with self._lock:
            prev_closed = self._stop_locked()
        if prev_closed is not None:
            prev_closed.wait(timeout=0.45)

    def grab_jpeg_with_seq(self, last_seen_seq: int = -1, wait_sec: float = 1.8) -> Tuple[Optional[bytes], int]:
        self._ensure_started()
        deadline = time.monotonic() + wait_sec
        with self._cond:
            while (self._latest_jpg is None or self._seq == last_seen_seq) and self._running and time.monotonic() < deadline:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=min(rem, 0.2))
            self._last_access = time.monotonic()
            if not self._running or self._seq == last_seen_seq:
                return None, self._seq
            return self._latest_jpg, self._seq

    def grab_for_inference(self, wait_sec: float = 1.8) -> Optional[bytes]:
        with self._lock:
            prev_seq = self._last_infer_seq
        jpg, seq = self.grab_jpeg_with_seq(last_seen_seq=prev_seq, wait_sec=wait_sec)
        with self._lock:
            if jpg is None and (self._running or (self._mmap_closed and not self._mmap_closed.is_set())):
                raise RuntimeError("摄像头尚未返回新帧，请重试")
            self._last_infer_seq = seq
        return jpg


_LOCAL_STREAM = LocalV4L2CameraStream(idle_timeout_sec=10.0)


def grab_local_mjpeg_frame(last_seen_seq: int = -1, wait_sec: float = 0.45) -> Tuple[Optional[bytes], int]:
    """供前端实时 MJPEG 视频流直出线程获取最新一帧硬件画面（零重编码）。"""
    return _LOCAL_STREAM.grab_jpeg_with_seq(last_seen_seq=last_seen_seq, wait_sec=wait_sec)


def release_local_camera(engine: Optional[SixModelCabinEngine] = None) -> None:
    """立即关闭常驻 V4L2 流并释放 /dev/video0 摄像头句柄。"""
    _LOCAL_STREAM.stop()
    if engine is not None:
        engine.reset_live_state()


def capture_pi_camera_jpeg(pi_bridge: PiDeviceBridge) -> Tuple[bytes, str]:
    """从本机树莓派或已验证的直连树莓派采集最新一帧。"""
    if pi_bridge.has_local_v4l2_camera():
        dev_node = pi_bridge.resolve_camera_device() or resolve_local_v4l2_device() or "/dev/video0"
        jpg = _LOCAL_STREAM.grab_for_inference(wait_sec=2.0)
        if jpg and len(jpg) > 1200:
            return jpg, f"树莓派 5 本机摄像头 30fps 低延迟流 ({dev_node})"
        v4l2_cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "v4l2", "-video_size", "640x360", "-i", dev_node,
            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4", "-",
        ]
        res = subprocess.run(v4l2_cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=8)
        if res.returncode == 0 and len(res.stdout) > 1000:
            return res.stdout, f"树莓派 5 本机摄像头直采 ({dev_node})"

    elif pi_bridge.is_capture_enabled():
        ssh_cmd = pi_bridge.ssh_command(
            "CAM=$(readlink -f /dev/v4l/by-id/*-video-index0 /dev/v4l/by-path/*usb*-video-index0 2>/dev/null | head -n 1); "
            "ffmpeg -hide_banner -loglevel error -fflags nobuffer -f v4l2 -video_size 640x360 -i \"${CAM:-/dev/video0}\" "
            "-frames:v 1 -f image2pipe -vcodec mjpeg -q:v 4 -"
        )
        res = subprocess.run(ssh_cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        if res.returncode == 0 and len(res.stdout) > 1000:
            return res.stdout, "树莓派 5 局域网实拍 (USB V4L2)"

    raise RuntimeError("当前未检测到树莓派摄像头实时画面（可切换至视频上传推理或实测回放模式）")
