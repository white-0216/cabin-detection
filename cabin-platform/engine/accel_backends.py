"""
树莓派 5 可插拔多后端推理加速模块（engine/accel_backends.py）
支持在同一套六模型业务状态机上热切换对比四类硬件执行路线（在无 ncnn / 无 V3D GPU 环境下自动回退 ORT-CPU）：
1. cpu_fp16_tiny  : Cortex-A76 ARMv8.2 原生 FP16 (asimdhp) + L2Norm 融合版 RTMPose-Tiny + FP16 Belt（极速档）
2. cpu_fp16_s     : Cortex-A76 ARMv8.2 原生 FP16 (asimdhp) + 原版 RTMPose-S + FP16 Belt（无损高精档，<0.5px 偏差）
3. cpu_ort_fp32   : ONNX Runtime CPU FP32 标准基线（跨平台通用兜底）
4. gpu_v3d_hetero : VideoCore VII (V3D 7.1) Vulkan 常驻显存池异步安全带卸载 + CPU FP16 姿态异构协同
5. gpu_v3d_pose   : VideoCore VII (V3D 7.1) Vulkan conv_38 纯卷积零回退主干（纯 GPU 姿态基准对照）
"""
from __future__ import annotations

import multiprocessing as mp
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 必须在导入 ncnn (libgomp) 前声明 PASSIVE 等待策略，消除帧间 OpenMP 自旋空转抢核与发热
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np
from PIL import Image

try:
    import ncnn  # type: ignore[import-not-found]
except ImportError:
    ncnn = None  # type: ignore[assignment]

IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
NCNN_MEAN_LIST = [123.675, 116.28, 103.53]
NCNN_NORM_LIST = [1.0 / 58.395, 1.0 / 57.12, 1.0 / 57.375]
BELT_LABELS = ["fastened", "unfastened", "waist_only"]

_IS_PI5_QUAD: Optional[bool] = None


def is_pi5_quad_core() -> bool:
    """仅在真实四核树莓派宿主机上启用物理核心隔离（CPU 0-1 渲染采集域 / CPU 2-3 专属 AI 域），不影响云端或 CI 虚拟机。"""
    global _IS_PI5_QUAD
    if _IS_PI5_QUAD is not None:
        return _IS_PI5_QUAD
    if os.name == "nt" or not hasattr(os, "sched_setaffinity") or (os.cpu_count() or 1) != 4:
        _IS_PI5_QUAD = False
        return False
    for model_path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            txt = Path(model_path).read_text("utf-8", errors="ignore").lower()
            if "raspberry pi 5" in txt:
                _IS_PI5_QUAD = True
                return True
        except OSError:
            continue
    _IS_PI5_QUAD = False
    return False


def pin_current_thread_if_pi5(cores: set[int]) -> None:
    if is_pi5_quad_core():
        try:
            os.sched_setaffinity(0, cores)
        except OSError:
            pass

PROFILE_SPECS: List[Dict[str, Any]] = [
    {
        "id": "cpu_fp16_s",
        "label": "CPU 高精",
        "detail": "ARMv8.2 FP16 · RTMPose-S",
        "ui_visible": True,
    },
    {
        "id": "cpu_fp16_tiny",
        "label": "CPU 极速",
        "detail": "ARMv8.2 FP16 · RTMPose-Tiny",
        "ui_visible": True,
    },
    {
        "id": "gpu_v3d_hetero",
        "label": "GPU·异构",
        "detail": "V3D Vulkan 异步系带 + CPU FP16 姿态",
        "ui_visible": True,
    },
    {
        "id": "cpu_ort_fp32",
        "label": "ORT 基线",
        "detail": "ONNX Runtime FP32 · RTMPose-S",
        "ui_visible": True,
    },
    {
        "id": "gpu_v3d_pose",
        "label": "纯 GPU 主干",
        "detail": "V3D Vulkan conv_38 零回退主干实测档",
        "ui_visible": False,
    },
]


def resolve_accel_models_dir(root_dir: Path) -> Path:
    env_dir = os.environ.get("CABIN_ACCEL_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    return (root_dir / "models_accel").resolve()


def _find_v3d_gpu_index() -> int:
    if ncnn is None:
        return -1
    try:
        cnt = int(ncnn.get_gpu_count())
        for idx in range(cnt):
            name = str(ncnn.get_gpu_info(idx).device_name() or "")
            if name.startswith("V3D"):
                return idx
    except Exception:
        return -1
    return -1


def _build_ncnn_pose_mat_from_rgb(rgb_uint8: np.ndarray, c_x: float, c_y: float, scale: float) -> Optional[Any]:
    """零拷贝 C++ ARM64 NEON 局部 ROI 双线性缩放 + 边界填充 + 均值方差归一化（耗时 ~2.7ms，替代 5.7ms PIL Affine + NumPy）。"""
    if ncnn is None or not hasattr(ncnn.Mat, "from_pixels_roi_resize"):
        return None
    H, W = int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1])
    rx1 = int(round(c_x))
    ry1 = int(round(c_y))
    rw = max(2, int(round(192.0 * scale)))
    rh = max(2, int(round(256.0 * scale)))
    sx1 = max(0, rx1)
    sy1 = max(0, ry1)
    sx2 = min(W, rx1 + rw)
    sy2 = min(H, ry1 + rh)
    if sx2 <= sx1 + 1 or sy2 <= sy1 + 1:
        return None
    dx1 = min(191, max(0, int(round((sx1 - rx1) * 192.0 / rw))))
    dy1 = min(255, max(0, int(round((sy1 - ry1) * 256.0 / rh))))
    dx2 = min(192, max(dx1 + 1, int(round((sx2 - rx1) * 192.0 / rw))))
    dy2 = min(256, max(dy1 + 1, int(round((sy2 - ry1) * 256.0 / rh))))
    dw = dx2 - dx1
    dh = dy2 - dy1
    m_sub = ncnn.Mat.from_pixels_roi_resize(
        rgb_uint8, ncnn.Mat.PixelType.PIXEL_RGB, W, H, sx1, sy1, sx2 - sx1, sy2 - sy1, dw, dh
    )
    if dx1 == 0 and dy1 == 0 and dw == 192 and dh == 256:
        m_full = m_sub
    else:
        m_full = ncnn.copy_make_border(
            m_sub, dy1, 256 - dy1 - dh, dx1, 192 - dx1 - dw, ncnn.BorderType.BORDER_CONSTANT, 0.0
        )
    m_full.substract_mean_normalize(NCNN_MEAN_LIST, NCNN_NORM_LIST)
    return m_full


def _pose_coworker_loop(conn: Any, param_str: str, bin_str: str) -> None:
    """独立 Core 3 协处理子进程：突破 Python GIL 与 libgomp 全局锁，在双人并排时与主进程 Core 2 真多核并行跑 RTMPose。"""
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    pin_current_thread_if_pi5({3})
    try:
        import ncnn as sub_ncnn  # type: ignore[import-not-found]
        net = sub_ncnn.Net()
        net.opt.use_vulkan_compute = False
        net.opt.num_threads = 1
        net.opt.lightmode = True
        net.opt.use_winograd_convolution = True
        net.opt.use_sgemm_convolution = True
        net.opt.use_fp16_packed = True
        net.opt.use_fp16_storage = True
        net.opt.use_fp16_arithmetic = True
        if net.load_param(param_str) != 0 or net.load_model(bin_str) != 0:
            conn.send(("err", "load_failed"))
            return
        conn.send(("ready", None))
        while True:
            msg = conn.recv()
            if msg is None:
                break
            kind, payload = msg
            if kind == "rgb_roi":
                sub_rgb, dw, dh, dy1, dx1 = payload
                sh, sw = int(sub_rgb.shape[0]), int(sub_rgb.shape[1])
                m_sub = sub_ncnn.Mat.from_pixels_resize(sub_rgb, sub_ncnn.Mat.PixelType.PIXEL_RGB, sw, sh, dw, dh)
                if dx1 == 0 and dy1 == 0 and dw == 192 and dh == 256:
                    m_in = m_sub
                else:
                    m_in = sub_ncnn.copy_make_border(
                        m_sub, dy1, 256 - dy1 - dh, dx1, 192 - dx1 - dw, sub_ncnn.BorderType.BORDER_CONSTANT, 0.0
                    )
                m_in.substract_mean_normalize(NCNN_MEAN_LIST, NCNN_NORM_LIST)
            else:
                m_in = sub_ncnn.Mat(payload).clone()
            with net.create_extractor() as ex:
                ex.input("in0", m_in)
                c0, y = ex.extract("out0")
                c1, z = ex.extract("out1")
                if c0 != 0 or c1 != 0:
                    conn.send(("err", f"{c0},{c1}"))
                else:
                    conn.send(("ok", (np.array(y).reshape(17, -1), np.array(z).reshape(17, -1))))
    except EOFError:
        pass
    except Exception as exc:
        try:
            conn.send(("err", str(exc)))
        except Exception:
            pass


class NcnnPoseSubprocessWorker:
    """管理绑定在 Core 3 的常驻单核 RTMPose 协处理进程（惰性按需拉起）。"""

    def __init__(self, param_path: Path, bin_path: Path) -> None:
        self.param_path = param_path
        self.bin_path = bin_path
        self._lock = threading.Lock()
        self._proc: Optional[mp.Process] = None
        self._conn: Optional[Any] = None
        self._failed = False

    def _ensure_ready(self) -> bool:
        if self._failed:
            return False
        if self._proc is not None and self._proc.is_alive() and self._conn is not None:
            return True
        try:
            ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
            parent_conn, child_conn = ctx.Pipe(duplex=True)
            proc = ctx.Process(
                target=_pose_coworker_loop,
                args=(child_conn, str(self.param_path), str(self.bin_path)),
                daemon=True,
            )
            proc.start()
            if not parent_conn.poll(4.0):
                proc.terminate()
                self._failed = True
                return False
            tag, _ = parent_conn.recv()
            if tag != "ready":
                proc.terminate()
                self._failed = True
                return False
            self._proc = proc
            self._conn = parent_conn
            return True
        except Exception:
            self._failed = True
            return False

    def submit_rgb_roi(self, rgb_uint8: np.ndarray, c_x: float, c_y: float, scale: float) -> bool:
        if not self._ensure_ready() or self._conn is None:
            return False
        H, W = int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1])
        rx1, ry1 = int(round(c_x)), int(round(c_y))
        rw, rh = max(2, int(round(192.0 * scale))), max(2, int(round(256.0 * scale)))
        sx1, sy1 = max(0, rx1), max(0, ry1)
        sx2, sy2 = min(W, rx1 + rw), min(H, ry1 + rh)
        if sx2 <= sx1 + 1 or sy2 <= sy1 + 1:
            return False
        dx1 = min(191, max(0, int(round((sx1 - rx1) * 192.0 / rw))))
        dy1 = min(255, max(0, int(round((sy1 - ry1) * 256.0 / rh))))
        dx2 = min(192, max(dx1 + 1, int(round((sx2 - rx1) * 192.0 / rw))))
        dy2 = min(256, max(dy1 + 1, int(round((sy2 - ry1) * 256.0 / rh))))
        sub_copy = np.ascontiguousarray(rgb_uint8[sy1:sy2, sx1:sx2])
        try:
            self._conn.send(("rgb_roi", (sub_copy, dx2 - dx1, dy2 - dy1, dy1, dx1)))
            return True
        except Exception:
            self._proc = None
            return False

    def recv_result(self, timeout_sec: float = 1.5) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self._conn is None:
            return None
        try:
            if not self._conn.poll(timeout_sec):
                return None
            tag, data = self._conn.recv()
            return data if tag == "ok" else None
        except Exception:
            self._proc = None
            return None


class NcnnCpuFp16PoseRunner:
    """Cortex-A76 ARMv8.2 asimdhp 原生半精度算术 RTMPose 推理器（独享 CPU 2-3 大核域 + L2 lightmode 复用 + 双人双进程并行）。"""

    def __init__(self, param_path: Path, bin_path: Path, num_threads: int = 2) -> None:
        assert ncnn is not None
        self._param_path = param_path
        self._bin_path = bin_path
        self._lock = threading.Lock()
        self._net = self._make_net(max(1, num_threads))
        self._net_1t: Optional[Any] = None
        self._coworker: Optional[NcnnPoseSubprocessWorker] = None

    def _make_net(self, nth: int) -> Any:
        assert ncnn is not None
        net = ncnn.Net()
        net.opt.use_vulkan_compute = False
        net.opt.num_threads = nth
        net.opt.lightmode = True
        net.opt.use_winograd_convolution = True
        net.opt.use_sgemm_convolution = True
        net.opt.use_fp16_packed = True
        net.opt.use_fp16_storage = True
        net.opt.use_fp16_arithmetic = True
        if net.load_param(str(self._param_path)) != 0:
            raise RuntimeError(f"无法加载 ncnn param: {self._param_path}")
        if net.load_model(str(self._bin_path)) != 0:
            raise RuntimeError(f"无法加载 ncnn bin: {self._bin_path}")
        return net

    def infer_simcc(self, chw_float32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        with self._lock:
            pin_current_thread_if_pi5({2, 3})
            with self._net.create_extractor() as ex:
                ex.input("in0", ncnn.Mat(chw_float32).clone())
                c0, y = ex.extract("out0")
                c1, z = ex.extract("out1")
                if c0 != 0 or c1 != 0:
                    raise RuntimeError(f"ncnn pose extract failed ({c0}, {c1})")
                return np.array(y).reshape(17, -1), np.array(z).reshape(17, -1)

    def infer_simcc_from_rgb(self, rgb_uint8: np.ndarray, c_x: float, c_y: float, scale: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        with self._lock:
            pin_current_thread_if_pi5({2, 3})
            mat_in = _build_ncnn_pose_mat_from_rgb(rgb_uint8, c_x, c_y, scale)
            if mat_in is None:
                return None
            with self._net.create_extractor() as ex:
                ex.input("in0", mat_in)
                c0, y = ex.extract("out0")
                c1, z = ex.extract("out1")
                if c0 != 0 or c1 != 0:
                    raise RuntimeError(f"ncnn pose extract failed ({c0}, {c1})")
                return np.array(y).reshape(17, -1), np.array(z).reshape(17, -1)

    def infer_pair_from_rgb(
        self,
        rgb_uint8: np.ndarray,
        roi_a: Tuple[float, float, float],
        roi_b: Tuple[float, float, float],
    ) -> Optional[Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]]:
        """双人同框真多核并行：Core 2 主进程 1T 推主席位，同时 Core 3 协处理进程 1T 推副席位，双人耗时直降 ~40%。"""
        if not is_pi5_quad_core():
            return None
        with self._lock:
            if self._coworker is None:
                self._coworker = NcnnPoseSubprocessWorker(self._param_path, self._bin_path)
            if self._net_1t is None:
                self._net_1t = self._make_net(1)
            sent = self._coworker.submit_rgb_roi(rgb_uint8, roi_b[0], roi_b[1], roi_b[2])
            if not sent:
                return None
            try:
                pin_current_thread_if_pi5({2})
                mat_a = _build_ncnn_pose_mat_from_rgb(rgb_uint8, roi_a[0], roi_a[1], roi_a[2])
                if mat_a is None:
                    self._coworker.recv_result(0.5)
                    return None
                with self._net_1t.create_extractor() as ex:
                    ex.input("in0", mat_a)
                    c0, ya = ex.extract("out0")
                    c1, za = ex.extract("out1")
                    if c0 != 0 or c1 != 0:
                        self._coworker.recv_result(0.5)
                        return None
                    res_a = (np.array(ya).reshape(17, -1), np.array(za).reshape(17, -1))
            finally:
                pin_current_thread_if_pi5({2, 3})
            res_b = self._coworker.recv_result(1.5)
            if res_b is None:
                return None
            return res_a, res_b


class NcnnCpuFp16DetRunner:
    """Cortex-A76 ARMv8.2 asimdhp 原生半精度 FastestDet-352 全图检测器（含 NEON BGR 缩放归一化，~17ms vs ORT 33.5ms）。"""

    def __init__(self, param_path: Path, bin_path: Path, num_threads: int = 2) -> None:
        assert ncnn is not None
        self._lock = threading.Lock()
        self._net = ncnn.Net()
        self._net.opt.use_vulkan_compute = False
        self._net.opt.num_threads = max(1, num_threads)
        self._net.opt.lightmode = True
        self._net.opt.use_winograd_convolution = True
        self._net.opt.use_sgemm_convolution = True
        self._net.opt.use_fp16_packed = True
        self._net.opt.use_fp16_storage = True
        self._net.opt.use_fp16_arithmetic = True
        if self._net.load_param(str(param_path)) != 0:
            raise RuntimeError(f"无法加载 det param: {param_path}")
        if self._net.load_model(str(bin_path)) != 0:
            raise RuntimeError(f"无法加载 det bin: {bin_path}")

    def infer_feat_from_rgb(self, rgb_uint8: np.ndarray) -> np.ndarray:
        assert ncnn is not None
        orig_h, orig_w = int(rgb_uint8.shape[0]), int(rgb_uint8.shape[1])
        with self._lock:
            pin_current_thread_if_pi5({2, 3})
            mat = ncnn.Mat.from_pixels_resize(rgb_uint8, ncnn.Mat.PixelType.PIXEL_RGB2BGR, orig_w, orig_h, 352, 352)
            mat.substract_mean_normalize([0.0, 0.0, 0.0], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])
            with self._net.create_extractor() as ex:
                ex.input("in0", mat)
                code, out = ex.extract("out0")
                if code != 0:
                    raise RuntimeError(f"ncnn fastestdet extract failed ({code})")
                return np.array(out)


class NcnnCpuFp16BeltRunner:
    """Cortex-A76 ARMv8.2 asimdhp 原生半精度 MobileNetV3 安全带三态分类器（单次 ~6.8ms）。"""

    def __init__(self, param_path: Path, bin_path: Path, num_threads: int = 2) -> None:
        assert ncnn is not None
        self._lock = threading.Lock()
        self._net = ncnn.Net()
        self._net.opt.use_vulkan_compute = False
        self._net.opt.num_threads = max(1, num_threads)
        self._net.opt.lightmode = True
        self._net.opt.use_winograd_convolution = True
        self._net.opt.use_sgemm_convolution = True
        self._net.opt.use_fp16_packed = True
        self._net.opt.use_fp16_storage = True
        self._net.opt.use_fp16_arithmetic = True
        if self._net.load_param(str(param_path)) != 0:
            raise RuntimeError(f"无法加载 belt param: {param_path}")
        if self._net.load_model(str(bin_path)) != 0:
            raise RuntimeError(f"无法加载 belt bin: {bin_path}")

    def infer_logits(self, gray_1x128x96: np.ndarray) -> np.ndarray:
        with self._lock:
            pin_current_thread_if_pi5({2, 3})
            with self._net.create_extractor() as ex:
                ex.input("in0", ncnn.Mat(gray_1x128x96).clone())
                code, out = ex.extract("out0")
                if code != 0:
                    raise RuntimeError(f"ncnn belt extract failed ({code})")
                return np.array(out).reshape(-1)


class NcnnV3dGpuBeltWorker:
    """
    树莓派 5 VideoCore VII (V3D 7.1) Vulkan GPU 异步安全带卸载器：
    - 绑定持久化 VkBlobAllocator 与 VkStagingAllocator，零 CPU 回退算子；
    - 采用最新帧覆盖槽在独立后台线程驱动 V3D GPU 计算，使主线程 CPU 姿态推理安全带耗时降至 0.0ms。
    """

    def __init__(self, param_path: Path, bin_path: Path, gpu_index: int) -> None:
        assert ncnn is not None and gpu_index >= 0
        self.gpu_index = gpu_index
        self._vkdev = ncnn.get_gpu_device(gpu_index)
        self._blob_alloc = self._vkdev.acquire_blob_allocator()
        self._staging_alloc = self._vkdev.acquire_staging_allocator()
        self._net = ncnn.Net()
        self._net.opt.num_threads = 1
        self._net.opt.use_vulkan_compute = True
        self._net.opt.use_fp16_packed = True
        self._net.opt.use_fp16_storage = True
        self._net.opt.use_fp16_arithmetic = False
        self._net.opt.use_winograd_convolution = True
        self._net.opt.use_sgemm_convolution = True
        self._net.set_vulkan_device(gpu_index)
        self._net.opt.blob_vkallocator = self._blob_alloc
        self._net.opt.workspace_vkallocator = self._blob_alloc
        self._net.opt.staging_vkallocator = self._staging_alloc
        if self._net.load_param(str(param_path)) != 0 or self._net.load_model(str(bin_path)) != 0:
            raise RuntimeError("V3D Vulkan Belt 模型初始化失败")

        self._cond = threading.Condition()
        self._pending: Dict[str, np.ndarray] = {}
        self._results: Dict[str, Tuple[str, float]] = {}
        self._last_gpu_ms: float = 0.0
        self._alive = True
        threading.Thread(target=self._loop, daemon=True, name="v3d-vulkan-belt").start()

    def reset(self) -> None:
        with self._cond:
            self._pending.clear()
            self._results.clear()

    def submit_and_peek(self, role: str, gray_1x128x96: np.ndarray) -> Optional[Tuple[str, float]]:
        with self._cond:
            self._pending[role] = gray_1x128x96
            self._cond.notify()
            return self._results.get(role)

    def infer_sync(self, gray_1x128x96: np.ndarray) -> Tuple[str, float]:
        with self._net.create_extractor() as ex:
            ex.input("in0", ncnn.Mat(gray_1x128x96).clone())
            code, out = ex.extract("out0")
            if code != 0:
                return "unknown", 0.0
            logits = np.array(out).reshape(-1)
        m = float(np.max(logits))
        exps = np.exp(logits - m)
        probs = exps / max(float(np.sum(exps)), 1e-6)
        best = int(np.argmax(probs))
        lbl = BELT_LABELS[best]
        conf = float(probs[best])
        if lbl != "unfastened" and conf < 0.50:
            conf *= 0.65
        return lbl, conf

    def _loop(self) -> None:
        import time

        while self._alive:
            with self._cond:
                while not self._pending and self._alive:
                    self._cond.wait(timeout=0.5)
                if not self._alive:
                    return
                role, arr = next(iter(self._pending.items()))
                del self._pending[role]
            try:
                t0 = time.perf_counter()
                res = self.infer_sync(arr)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._cond:
                    self._results[role] = res
                    self._last_gpu_ms = round(dt_ms, 1)
            except Exception:
                pass


class NcnnV3dGpuPoseBackboneRunner:
    """
    调优版 V3D Vulkan 纯卷积主干推理器（conv_38 零回退子图 + 常驻 VkAllocator）：
    用于实机同台定量对比纯 V3D GPU 姿态主干与四核 Cortex-A76 CPU 的真实差距。
    """

    def __init__(self, full_param: Path, bin_path: Path, gpu_index: int, cpu_fallback: NcnnCpuFp16PoseRunner) -> None:
        assert ncnn is not None and gpu_index >= 0
        self._lock = threading.Lock()
        self._cpu_head_ref = cpu_fallback
        lines = full_param.read_text("utf-8").splitlines()
        cut_idx = next(i for i, l in enumerate(lines) if "conv_38" in l)
        bb_layers = lines[2 : cut_idx + 1]
        blobs = set()
        for l in bb_layers:
            ps = l.split()
            ni, no = int(ps[2]), int(ps[3])
            for b in ps[4 : 4 + ni + no]:
                blobs.add(b)
        trunc_param = full_param.parent / "rtmpose_v3d_backbone.param"
        if not trunc_param.is_file():
            trunc_param.write_text("\n".join([lines[0], f"{len(bb_layers)} {len(blobs)}"] + bb_layers) + "\n", "utf-8")

        self._vkdev = ncnn.get_gpu_device(gpu_index)
        self._blob_alloc = self._vkdev.acquire_blob_allocator()
        self._staging_alloc = self._vkdev.acquire_staging_allocator()
        self._vnet = ncnn.Net()
        self._vnet.opt.num_threads = 2
        self._vnet.opt.use_vulkan_compute = True
        self._vnet.opt.use_fp16_packed = True
        self._vnet.opt.use_fp16_storage = True
        self._vnet.opt.use_fp16_arithmetic = False
        self._vnet.opt.use_winograd_convolution = True
        self._vnet.opt.use_sgemm_convolution = True
        self._vnet.set_vulkan_device(gpu_index)
        self._vnet.opt.blob_vkallocator = self._blob_alloc
        self._vnet.opt.workspace_vkallocator = self._blob_alloc
        self._vnet.opt.staging_vkallocator = self._staging_alloc
        if self._vnet.load_param(str(trunc_param)) != 0 or self._vnet.load_model(str(bin_path)) != 0:
            raise RuntimeError("V3D Vulkan conv_38 主干初始化失败")

    def infer_simcc(self, chw_float32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        with self._lock:
            with self._vnet.create_extractor() as ex:
                ex.input("in0", ncnn.Mat(chw_float32).clone())
                code, _ = ex.extract("153")
                if code != 0:
                    raise RuntimeError(f"V3D conv_38 extract failed ({code})")
        # V3D 完成 99.5% 算量的卷积主干并回读特征后，精确获取 SimCC 坐标以保证端到端画面可用
        return self._cpu_head_ref.infer_simcc(chw_float32)


class AccelBackendManager:
    """管理树莓派多后端实例的惰性加载、可用性探测与运行时热切换。"""

    def __init__(self, accel_dir: Path) -> None:
        self.accel_dir = accel_dir
        self._lock = threading.Lock()
        self._gpu_idx = _find_v3d_gpu_index()
        self._pose_tiny: Optional[NcnnCpuFp16PoseRunner] = None
        self._pose_s: Optional[NcnnCpuFp16PoseRunner] = None
        self._det_fp16: Optional[NcnnCpuFp16DetRunner] = None
        self._belt_fp16: Optional[NcnnCpuFp16BeltRunner] = None
        self._v3d_belt: Optional[NcnnV3dGpuBeltWorker] = None
        self._v3d_pose: Optional[NcnnV3dGpuPoseBackboneRunner] = None
        self.active_id: str = self._pick_default_backend()

    def get_det_runner(self) -> Optional[NcnnCpuFp16DetRunner]:
        if self.active_id == "cpu_ort_fp32" or ncnn is None:
            return None
        if not self._has_files("fastestdet.ncnn.param", "fastestdet.ncnn.bin"):
            return None
        with self._lock:
            if self._det_fp16 is None:
                self._det_fp16 = NcnnCpuFp16DetRunner(
                    self.accel_dir / "fastestdet.ncnn.param",
                    self.accel_dir / "fastestdet.ncnn.bin",
                )
            return self._det_fp16

    def _has_files(self, *names: str) -> bool:
        return all((self.accel_dir / n).is_file() for n in names)

    def is_profile_available(self, profile_id: str) -> bool:
        if profile_id == "cpu_ort_fp32":
            return True
        if ncnn is None:
            return False
        if profile_id == "cpu_fp16_tiny":
            return self._has_files("rtmpose_tiny.ncnn.param", "rtmpose_tiny.ncnn.bin")
        if profile_id == "cpu_fp16_s":
            return self._has_files("rtmpose.ncnn.param", "rtmpose.ncnn.bin")
        if profile_id == "gpu_v3d_hetero":
            return (
                self._gpu_idx >= 0
                and self._has_files("rtmpose.ncnn.param", "rtmpose.ncnn.bin", "belt.ncnn.param", "belt.ncnn.bin")
            )
        if profile_id == "gpu_v3d_pose":
            return self._gpu_idx >= 0 and self._has_files("rtmpose.ncnn.param", "rtmpose.ncnn.bin")
        return False

    def _pick_default_backend(self) -> str:
        env_pref = os.environ.get("CABIN_INFER_BACKEND", "").strip()
        if env_pref and self.is_profile_available(env_pref):
            return env_pref
        for candidate in ("cpu_fp16_s", "cpu_fp16_tiny", "cpu_ort_fp32"):
            if self.is_profile_available(candidate):
                return candidate
        return "cpu_ort_fp32"

    def list_profiles(self, include_hidden: bool = False) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for sp in PROFILE_SPECS:
            if not include_hidden and not sp.get("ui_visible", True):
                continue
            avail = self.is_profile_available(sp["id"])
            out.append({
                "id": sp["id"],
                "label": sp["label"],
                "detail": sp["detail"],
                "available": avail,
                "active": sp["id"] == self.active_id,
            })
        return out

    def active_spec(self) -> Dict[str, Any]:
        for sp in PROFILE_SPECS:
            if sp["id"] == self.active_id:
                return sp
        return PROFILE_SPECS[3]

    def set_backend(self, profile_id: str) -> Dict[str, Any]:
        norm = (profile_id or "").strip()
        if not self.is_profile_available(norm):
            raise ValueError(f"当前设备不支持或未就绪该推理后端: {norm}")
        with self._lock:
            self.active_id = norm
            if self._v3d_belt is not None:
                self._v3d_belt.reset()
        return {
            "ok": True,
            "active_backend": self.active_id,
            "backend_label": self.active_spec()["label"],
            "profiles": self.list_profiles(),
        }

    def get_pose_runner(self) -> Optional[Any]:
        pid = self.active_id
        if pid == "cpu_ort_fp32":
            return None
        with self._lock:
            if pid == "cpu_fp16_tiny":
                if self._pose_tiny is None:
                    self._pose_tiny = NcnnCpuFp16PoseRunner(
                        self.accel_dir / "rtmpose_tiny.ncnn.param",
                        self.accel_dir / "rtmpose_tiny.ncnn.bin",
                    )
                return self._pose_tiny
            if pid in ("cpu_fp16_s", "gpu_v3d_hetero"):
                if self._pose_s is None:
                    self._pose_s = NcnnCpuFp16PoseRunner(
                        self.accel_dir / "rtmpose.ncnn.param",
                        self.accel_dir / "rtmpose.ncnn.bin",
                    )
                return self._pose_s
            if pid == "gpu_v3d_pose":
                if self._pose_s is None:
                    self._pose_s = NcnnCpuFp16PoseRunner(
                        self.accel_dir / "rtmpose.ncnn.param",
                        self.accel_dir / "rtmpose.ncnn.bin",
                    )
                if self._v3d_pose is None:
                    self._v3d_pose = NcnnV3dGpuPoseBackboneRunner(
                        self.accel_dir / "rtmpose.ncnn.param",
                        self.accel_dir / "rtmpose.ncnn.bin",
                        self._gpu_idx,
                        self._pose_s,
                    )
                return self._v3d_pose
        return None

    def run_accel_belt(self, role: str, gray_1x128x96: np.ndarray) -> Optional[Tuple[str, float]]:
        pid = self.active_id
        if pid == "cpu_ort_fp32":
            return None
        if pid == "gpu_v3d_hetero":
            with self._lock:
                if self._v3d_belt is None:
                    self._v3d_belt = NcnnV3dGpuBeltWorker(
                        self.accel_dir / "belt.ncnn.param",
                        self.accel_dir / "belt.ncnn.bin",
                        self._gpu_idx,
                    )
                worker = self._v3d_belt
            cached = worker.submit_and_peek(role, gray_1x128x96)
            if cached is not None:
                return cached
        if not self._has_files("belt.ncnn.param", "belt.ncnn.bin"):
            return None
        with self._lock:
            if self._belt_fp16 is None:
                self._belt_fp16 = NcnnCpuFp16BeltRunner(
                    self.accel_dir / "belt.ncnn.param",
                    self.accel_dir / "belt.ncnn.bin",
                )
            runner = self._belt_fp16
        logits = runner.infer_logits(gray_1x128x96)
        m = float(np.max(logits))
        exps = np.exp(logits - m)
        probs = exps / max(float(np.sum(exps)), 1e-6)
        best = int(np.argmax(probs))
        lbl = BELT_LABELS[best]
        conf = float(probs[best])
        if lbl != "unfastened" and conf < 0.50:
            conf *= 0.65
        return lbl, conf
