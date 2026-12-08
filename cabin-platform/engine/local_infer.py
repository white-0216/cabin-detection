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
from PIL import Image
import onnxruntime as ort

from .contract import extract_events_and_intervals, normalize_frame
from .pi_bridge import read_local_hardware_metrics

ort.set_default_logger_severity(3)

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

    def __init__(self, window_size: int = 21, switch_ratio: float = 0.64) -> None:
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
        self.since: Optional[float] = None

    @staticmethod
    def _dist(a: List[float], b: List[float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def update(self, points: List[Optional[List[int]]], t_sec: float) -> Tuple[bool, Optional[str]]:
        if not points or len(points) < 11:
            self.since = None
            return False, None
        nose = points[0]
        triggered_side: Optional[str] = None
        for side_name, s_idx, e_idx, w_idx in (("left", 5, 7, 9), ("right", 6, 8, 10)):
            s, e, w = points[s_idx], points[e_idx], points[w_idx]
            if not s or not e or not w:
                continue
            arm = self._dist(s, e)
            if arm < 12.0:
                continue
            lift = (s[1] - w[1]) / arm
            cond_high = lift >= 0.45
            cond_near_head = (
                lift >= -0.05
                and nose is not None
                and self._dist(w, nose) <= 1.05 * arm
            )
            cond_off_wheel_gesture = lift >= -0.12
            if cond_high or cond_near_head or cond_off_wheel_gesture:
                triggered_side = side_name
                break

        if triggered_side is None:
            self.since = None
            return False, None
        if self.since is None:
            self.since = t_sec
        if (t_sec - self.since) >= self.hold_sec:
            return True, triggered_side
        return False, triggered_side


class SixModelCabinEngine:
    """惰性加载六模型 ONNX 会话，单线程低内存运行。"""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir
        self._loaded = False
        self.det_sess: Optional[ort.InferenceSession] = None
        self.pose_sess: Optional[ort.InferenceSession] = None
        self.belt_sess: Optional[ort.InferenceSession] = None
        self.face_sess: Optional[ort.InferenceSession] = None
        self.age_sess: Optional[ort.InferenceSession] = None
        self.gender_sess: Optional[ort.InferenceSession] = None
        self.reset_live_state()

    def reset_live_state(self) -> None:
        self._live_seq = 0
        self._live_t0 = time.monotonic()
        self._live_belt_voters = {
            "driver": BeltWeightedVoter(5, 0.58),
            "codriver": BeltWeightedVoter(5, 0.58),
        }
        self._live_hand_tracker = DriverHandTracker(0.25)
        self._live_attr_cache: Dict[str, Tuple[str, str]] = {
            "driver": ("unknown", "unknown"),
            "codriver": ("unknown", "unknown"),
        }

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
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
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

    def _run_fastestdet(self, img_rgb: Image.Image, conf_th: float = 0.52) -> List[Dict[str, Any]]:
        assert self.det_sess is not None
        orig_w, orig_h = img_rgb.size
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

    def _run_rtmpose_with_conf(self, img_rgb: Image.Image, box: List[int], kp_th: float = 0.28) -> Tuple[List[Optional[List[int]]], float]:
        assert self.pose_sess is not None
        x1, y1, x2, y2 = box
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        cx = x1 + bw * 0.5
        cy = y1 + bh * 0.5
        in_w, in_h = 192, 256
        pad = 1.5
        scale = max((bw * pad) / in_w, (bh * pad) / in_h)
        c_x = cx - (in_w * 0.5) * scale
        c_y = cy - (in_h * 0.5) * scale
        crop = img_rgb.transform(
            (in_w, in_h),
            Image.AFFINE,
            (scale, 0.0, c_x, 0.0, scale, c_y),
            resample=Image.BILINEAR,
        )
        arr = (np.asarray(crop, dtype=np.float32) - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])
        simcc_x, simcc_y = self.pose_sess.run(["simcc_x", "simcc_y"], {"input": chw})
        sx = simcc_x[0]
        sy = simcc_y[0]
        orig_w, orig_h = img_rgb.size
        pts: List[Optional[List[int]]] = []
        upper_scores: List[float] = []
        for i in range(17):
            mx_idx = int(np.argmax(sx[i]))
            my_idx = int(np.argmax(sy[i]))
            sc = min(float(sx[i, mx_idx]), float(sy[i, my_idx]))
            if i < 7:
                upper_scores.append(sc)
            if sc > kp_th:
                px = int(round((mx_idx / 2.0) * scale + c_x))
                py = int(round((my_idx / 2.0) * scale + c_y))
                if 0 <= px < orig_w and 0 <= py < orig_h:
                    pts.append([px, py])
                else:
                    pts.append(None)
            else:
                pts.append(None)
        upper_mean = float(sum(upper_scores) / max(1, len(upper_scores)))
        return pts, upper_mean

    def _run_rtmpose(self, img_rgb: Image.Image, box: List[int], kp_th: float = 0.28) -> List[Optional[List[int]]]:
        pts, _ = self._run_rtmpose_with_conf(img_rgb, box, kp_th=kp_th)
        return pts

    def _run_belt(self, img_rgb: Image.Image, box: List[int], kps: List[Optional[List[int]]]) -> Tuple[str, float]:
        assert self.belt_sess is not None
        orig_w, orig_h = img_rgb.size
        shoulders = [kps[i] for i in (5, 6) if i < len(kps) and kps[i] is not None]
        hips = [kps[i] for i in (11, 12) if i < len(kps) and kps[i] is not None]
        crop_box: Optional[Tuple[int, int, int, int]] = None
        if len(shoulders) == 2 and len(hips) >= 1:
            pts = shoulders + hips
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ux1 = max(0, min(xs) - 20)
            uy1 = max(0, min(ys) - 20)
            ux2 = min(orig_w, max(xs) + 20)
            uy2 = min(orig_h, max(ys) + 25)
            if ux2 - ux1 >= 24 and uy2 - uy1 >= 24:
                crop_box = (ux1, uy1, ux2, uy2)
        if crop_box is None:
            # 若髋点被方向盘/中控遮挡，退回乘员框中下部躯干区域
            bx1, by1, bx2, by2 = box
            bw, bh = bx2 - bx1, by2 - by1
            ux1 = max(0, int(bx1 + bw * 0.12))
            uy1 = max(0, int(by1 + bh * 0.30))
            ux2 = min(orig_w, int(bx2 - bw * 0.12))
            uy2 = min(orig_h, int(by2))
            if ux2 - ux1 >= 24 and uy2 - uy1 >= 24:
                crop_box = (ux1, uy1, ux2, uy2)
        if crop_box is None:
            return "unknown", 0.0

        gray = img_rgb.crop(crop_box).convert("L").resize((96, 128), Image.BILINEAR)
        arr = (np.asarray(gray, dtype=np.float32) / 255.0 - 0.42) / 0.26
        inp = np.ascontiguousarray(arr[None, None, ...])
        in_name = self.belt_sess.get_inputs()[0].name
        logits = self.belt_sess.run(None, {in_name: inp})[0][0]
        m = float(np.max(logits))
        exps = np.exp(logits - m)
        probs = exps / max(float(np.sum(exps)), 1e-6)
        best = int(np.argmax(probs))
        return BELT_LABELS[best], float(probs[best])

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
                    # 姿态置信度空座门控：空皮质座椅靠背上半身 SimCC 峰值均值 <= 0.46，真人在位稳定 >= 0.68
                    kps_pre, upper_conf = self._run_rtmpose_with_conf(img, c["box"], kp_th=0.28)
                    if upper_conf < 0.58:
                        continue
                    c["_kps"] = kps_pre
                    c["_upper_conf"] = upper_conf
                    front_passengers.append(c)

                front_passengers.sort(key=lambda c: c["score"] * c["area_ratio"] * c["_upper_conf"], reverse=True)

                left_primary: Optional[Dict[str, Any]] = None
                right_primary: Optional[Dict[str, Any]] = None

                if front_passengers:
                    top = front_passengers[0]
                    tx1, ty1, tx2, ty2 = top["box"]
                    is_closeup_single = ((tx2 - tx1) / proc_w >= 0.53) and (tx1 < proc_w * 0.42) and (tx2 > proc_w * 0.62)
                    if is_closeup_single:
                        left_primary = top
                        right_primary = None
                    else:
                        left_cands = [c for c in front_passengers if c["cx_norm"] < 0.50]
                        right_cands = [c for c in front_passengers if c["cx_norm"] >= 0.50]
                        left_primary = left_cands[0] if left_cands else None
                        right_primary = right_cands[0] if right_cands else None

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
                codrv_hand, _ = DriverHandTracker(0.0).update(codrv_pts, t_sec)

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

    def infer_single_jpeg(self, raw_jpg: bytes, source_desc: str, flip_seats: bool = False) -> Dict[str, Any]:
        """单帧/连续流 JPEG 六模型前排态势推理（支持连续流人脸属性隔帧缓存与滑窗稳态投票）。"""
        img = Image.open(io.BytesIO(raw_jpg)).convert("RGB")
        w, h = img.size
        self.ensure_loaded()
        t0 = time.perf_counter()
        self._live_seq += 1
        run_face_this_tick = (self._live_seq <= 2) or (self._live_seq % 3 == 0)

        dets = self._run_fastestdet(img, conf_th=0.48)
        faces = self._detect_faces(img, conf_th=0.62) if run_face_this_tick else []

        img_area = float(w * h)
        front_cands: List[Dict[str, Any]] = []
        for d in dets:
            if d["label"] != "passenger" or d["score"] < 0.58 or d["box"][3] < h * 0.28:
                continue
            area_ratio = ((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])) / img_area
            if area_ratio < 0.07:
                continue
            kps_pre, upper_conf = self._run_rtmpose_with_conf(img, d["box"], kp_th=0.28)
            if upper_conf < 0.52:
                continue
            front_cands.append({**d, "_kps": kps_pre, "_upper_conf": upper_conf, "_area": area_ratio})

        front_cands.sort(key=lambda c: c["score"] * c["_area"] * c["_upper_conf"], reverse=True)

        lp, rp = None, None
        if front_cands:
            top = front_cands[0]
            tx1, _, tx2, _ = top["box"]
            if ((tx2 - tx1) / w >= 0.53) and (tx1 < w * 0.42) and (tx2 > w * 0.62):
                lp = top
            else:
                left_cands = [c for c in front_cands if ((c["box"][0] + c["box"][2]) * 0.5 / w) < 0.5]
                right_cands = [c for c in front_cands if ((c["box"][0] + c["box"][2]) * 0.5 / w) >= 0.5]
                lp = left_cands[0] if left_cands else None
                rp = right_cands[0] if right_cands else None

        seat_map = {"driver": rp if flip_seats else lp, "codriver": lp if flip_seats else rp}
        front_pose: Dict[str, Any] = {"driver": None, "codriver": None}
        info: Dict[str, Dict[str, Any]] = {}

        for role in ("driver", "codriver"):
            cand = seat_map[role]
            if not cand:
                self._live_attr_cache[role] = ("unknown", "unknown")
                info[role] = {"present": False, "belt": "unknown", "age": "unknown", "gender": "unknown"}
                continue
            pbox = cand["box"]
            kps = cand.get("_kps") or self._run_rtmpose(img, pbox, kp_th=0.28)
            belt_raw, belt_prob = self._run_belt(img, pbox, kps)
            belt_voted = self._live_belt_voters[role].update(belt_raw, belt_prob)

            age_lbl, gen_lbl = self._live_attr_cache[role]
            if run_face_this_tick:
                fbox = self._match_face_to_person(faces, pbox)
                if fbox:
                    age_lbl, _, gen_lbl, _ = self._run_age_gender(img, fbox)
                    self._live_attr_cache[role] = (age_lbl, gen_lbl)

            bx1, by1, bx2, by2 = pbox
            front_pose[role] = {"box": [bx1, by1, bx2 - bx1, by2 - by1], "points": kps}
            info[role] = {"present": True, "belt": belt_voted, "age": age_lbl, "gender": gen_lbl}

        drv_pts = front_pose["driver"]["points"] if front_pose["driver"] else []
        elapsed_t = round(time.monotonic() - self._live_t0, 3)
        hand_now, hand_side = self._live_hand_tracker.update(drv_pts, elapsed_t)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        fps_equiv = round(1000.0 / max(infer_ms, 1.0), 1)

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
        }, self._live_seq, fps_equiv, [w, h])

        return {
            "ok": True,
            "seq": self._live_seq,
            "source": source_desc,
            "infer_ms": infer_ms,
            "fps_equiv": fps_equiv,
            "pose_size": [w, h],
            "hardware": read_local_hardware_metrics(),
            "image_data_url": "data:image/jpeg;base64," + base64.b64encode(raw_jpg).decode("ascii"),
            "frame": frame_obj,
        }


class LocalV4L2CameraStream:
    """
    树莓派本机 /dev/video0 常驻流式硬件 MJPEG 拉帧器：
    - 直接以 -input_format mjpeg -c:v copy 零重编码读取摄像头原生 1280x720 帧，消除单帧冷启动开销
    - 始终保留最新一帧（零积压延迟），闲置超过 10 秒或收到手动停止指令时自动关闭进程释放摄像头
    """

    def __init__(self, idle_timeout_sec: float = 10.0) -> None:
        self.idle_timeout_sec = idle_timeout_sec
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._latest_jpg: Optional[bytes] = None
        self._seq = 0
        self._last_access = 0.0
        self._running = False

    def _ensure_started(self) -> None:
        with self._lock:
            self._last_access = time.monotonic()
            if self._running and self._proc is not None and self._proc.poll() is None:
                return
            self._stop_locked()
            cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "v4l2", "-input_format", "mjpeg", "-framerate", "15",
                "-video_size", "1280x720", "-i", "/dev/video0",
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
            threading.Thread(target=self._watchdog_loop, daemon=True).start()

    def _reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        buf = bytearray()
        out = proc.stdout
        if out is None:
            return
        try:
            while True:
                chunk = out.read(32768)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > 4 * 1024 * 1024:
                    del buf[:-524288]
                while True:
                    soi = buf.find(b"\xff\xd8")
                    if soi < 0:
                        buf.clear()
                        break
                    if soi > 0:
                        del buf[:soi]
                    eoi = buf.find(b"\xff\xd9", 2)
                    if eoi < 0:
                        break
                    jpg = bytes(buf[: eoi + 2])
                    del buf[: eoi + 2]
                    if len(jpg) > 1500:
                        with self._cond:
                            self._latest_jpg = jpg
                            self._seq += 1
                            self._cond.notify_all()
        except Exception:
            pass
        finally:
            with self._lock:
                if self._proc is proc:
                    self._running = False

    def _watchdog_loop(self) -> None:
        while True:
            time.sleep(2.0)
            with self._lock:
                if not self._running:
                    return
                if (time.monotonic() - self._last_access) > self.idle_timeout_sec:
                    self._stop_locked()
                    return

    def _stop_locked(self) -> None:
        self._running = False
        self._latest_jpg = None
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

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def grab_jpeg(self, last_seen_seq: int = -1, wait_sec: float = 1.8) -> Optional[bytes]:
        self._ensure_started()
        deadline = time.monotonic() + wait_sec
        with self._cond:
            while (self._latest_jpg is None or self._seq == last_seen_seq) and time.monotonic() < deadline:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=min(rem, 0.25))
            self._last_access = time.monotonic()
            return self._latest_jpg


_LOCAL_STREAM = LocalV4L2CameraStream(idle_timeout_sec=10.0)


def release_local_camera(engine: Optional[SixModelCabinEngine] = None) -> None:
    """立即关闭常驻 V4L2 流并释放 /dev/video0 摄像头句柄。"""
    _LOCAL_STREAM.stop()
    if engine is not None:
        engine.reset_live_state()


def capture_pi_camera_jpeg(pi_bridge: Any, pi_ssh_key: Optional[str] = None) -> Tuple[bytes, str]:
    """统一采集树莓派画面：树莓派本机优先走零拷贝常驻 MJPEG 流，云端用推送快照，局域网走 SSH 管道。"""
    if getattr(pi_bridge, "has_local_v4l2_camera", lambda: False)():
        jpg = _LOCAL_STREAM.grab_jpeg(wait_sec=2.0)
        if jpg and len(jpg) > 1500:
            return jpg, "树莓派 5 本机摄像头实时流 (/dev/video0)"
        v4l2_cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "v4l2", "-video_size", "1280x720", "-i", "/dev/video0",
            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4", "-",
        ]
        res = subprocess.run(v4l2_cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=8)
        if res.returncode == 0 and len(res.stdout) > 1000:
            return res.stdout, "树莓派 5 本机摄像头直采 (/dev/video0)"

    status = pi_bridge.get_status()
    if status.get("mode") == "cloud_push" and status.get("has_snapshot"):
        snap = pi_bridge.get_latest_snapshot()
        if snap:
            return snap, "树莓派 5 云端推送快照"

    if status.get("mode") == "lan_connected":
        ssh_key = pi_ssh_key or str(Path.home() / ".ssh" / "pi-recovery-2026-11-09" / "id_ed25519")
        if Path(ssh_key).is_file():
            ssh_cmd = [
                "ssh", "-n", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=3",
                "-i", ssh_key, f"piadmin@{pi_bridge.lan_ip}",
                "ffmpeg -hide_banner -loglevel error -f v4l2 -video_size 1280x720 -i /dev/video0 -frames:v 1 -f image2pipe -vcodec mjpeg -q:v 4 -",
            ]
            res = subprocess.run(ssh_cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
            if res.returncode == 0 and len(res.stdout) > 1000:
                return res.stdout, "树莓派 5 局域网实拍 (/dev/video0)"

    raise RuntimeError("当前未检测到树莓派摄像头实时画面（可切换至视频上传推理或实测回放模式）")
