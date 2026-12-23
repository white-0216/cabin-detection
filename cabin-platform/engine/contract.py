"""
统一帧级数据契约与内置实测片库加载器（供四个小组共同遵守的数据标准）
- 前端组：消费标准帧字段渲染多层画布、骨骼与告警时间轴
- 树莓派推理组：按同构字段上报实时状态或导出录像推理结果
- 大模型介入组：读取当前帧与近3秒状态摘要生成结构化风险研判
- 测试与指标组：基于帧序列自动比对区间真值并导出统计表格
"""
from __future__ import annotations

import collections
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

COCO_SKELETON_LINKS: List[Tuple[int, int]] = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
    (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9),
    (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
]

BELT_LABEL_ZH = {
    "fastened": "已规范系好",
    "belt": "已规范系好",
    "unfastened": "未系安全带",
    "no_belt": "未系安全带",
    "waist_only": "仅系腰带",
    "unknown": "待确认",
}

AGE_LABEL_ZH = {
    "0-6": "儿童 (0-6)",
    "8-16": "青少年 (8-16)",
    "18-100": "成人 (18+)",
    "unknown": "待识别",
}

GENDER_LABEL_ZH = {
    "male": "男",
    "female": "女",
    "unknown": "待识别",
}

# 精选五段 100% 原生座舱内前视广角无框实测片库定义（单行排布、零水印、零功能重叠）
BUILTIN_CLIPS_META: List[Dict[str, Any]] = [
    {
        "id": "driver-gesture",
        "title": "五模块全能综合总览",
        "tag": "五模块全亮 · 离盘与三态系带",
        "source_pack": "pair-frames.json",
        "source_key": "driver-gesture",
        "default_flip_seats": False,
        "summary": "前排双人在位，同步覆盖规范系带与异常系带、双席姿态倾角、主驾单手离盘告警、年龄性别与主动语音关怀",
    },
    {
        "id": "front-alert",
        "title": "主驾抬手扶头持续告警",
        "tag": "危险姿态 · 持续离盘长测",
        "source_pack": "pair-frames.json",
        "source_key": "front-alert",
        "default_flip_seats": False,
        "summary": "车载红外广角实拍，主驾左手长时间脱离方向盘抬起托头，持续触发危险姿态热力区间与语音劝导",
    },
    {
        "id": "lap",
        "title": "安全带仅系腰带细分难点",
        "tag": "三态系带 · 仅系腰带违规",
        "source_pack": "clean-extra-frames.json",
        "source_key": "lap",
        "default_flip_seats": False,
        "summary": "精准区分主驾规范斜挎绿带与副驾仅扣腰带缺失斜挎肩带的琥珀色违规警示",
    },
    {
        "id": "female-single",
        "title": "女性单席与后排隔离",
        "tag": "女性识别 · 1/2 后排抗干扰",
        "source_pack": "clean-extra-frames.json",
        "source_key": "female-single",
        "default_flip_seats": False,
        "summary": "车载红外广角女性主驾未系带动态握盘识别，精准隔离后排乘员与空副驾皮椅，稳定锁定 1/2 单席在位",
    },
    {
        "id": "empty",
        "title": "前排双空座零误报基线",
        "tag": "0/2 全空 · 空椅零误报",
        "source_pack": "clean-extra-frames.json",
        "source_key": "empty",
        "default_flip_seats": False,
        "summary": "前排双真皮座椅全空且后排有人晃动干扰场景，依靠姿态置信度门控实现 0/2 零误报静默基线",
    },
]


def normalize_belt_status(val: Optional[str]) -> str:
    if not val:
        return "unknown"
    v = str(val).strip().lower()
    if v in ("belt", "fastened"):
        return "fastened"
    if v in ("no_belt", "unfastened"):
        return "unfastened"
    if v == "waist_only":
        return "waist_only"
    return "unknown"


def normalize_frame(raw: Dict[str, Any], idx: int, fps: float, pose_size: List[int]) -> Dict[str, Any]:
    """将不同历史阶段导出的帧记录统一成标准契约结构。"""
    t = raw.get("sourceTime")
    if t is None:
        fid = raw.get("frame_id", idx)
        t = round(float(fid) / max(fps, 1.0), 3)
    else:
        t = round(float(t), 3)

    driver_belt = normalize_belt_status(raw.get("driver_belt_status"))
    codriver_belt = normalize_belt_status(raw.get("codriver_belt_status"))
    driver_present = bool(raw.get("driver_present", False))
    codriver_present = bool(raw.get("codriver_present", False))
    hand_raised = bool(raw.get("driver_hand_raised") is True)
    raw_hand_side = raw.get("driver_hand_side")
    hand_side = raw_hand_side if (hand_raised and raw_hand_side in ("left", "right", "both")) else None
    codriver_raised = raw.get("codriver_hand_raised") is True
    codriver_side = raw.get("codriver_hand_side")

    belt_warn = (
        (driver_present and driver_belt in ("unfastened", "waist_only"))
        or (codriver_present and codriver_belt in ("unfastened", "waist_only"))
    )

    front_pose = raw.get("front_pose") or {}
    seat_regions = raw.get("seat_regions") or {
        "driver": [0.06, 0.18, 0.44, 0.78],
        "codriver": [0.52, 0.18, 0.42, 0.78],
    }

    # 仅保留前端孪生座舱与评测真正消费的紧凑字段，避免千帧重复冗余常量撑大跨境传输体积
    compact_pose: Dict[str, Any] = {}
    for r_key in ("driver", "codriver"):
        rp = front_pose.get(r_key)
        if rp and (rp.get("points") or rp.get("box")):
            # 仅保留上半身 0..12 关键点（13..16 膝踝在车内恒为空）
            pts = rp.get("points")
            if isinstance(pts, list) and len(pts) > 13:
                pts = pts[:13]
            compact_pose[r_key] = {"box": rp.get("box"), "points": pts}

    return {
        "index": idx,
        "time": t,
        "target_count": int(driver_present) + int(codriver_present),
        "driver_present": driver_present,
        "codriver_present": codriver_present,
        "driver_belt_status": driver_belt,
        "driver_belt_raw": normalize_belt_status(raw.get("driver_belt_raw", driver_belt)),
        "codriver_belt_status": codriver_belt,
        "codriver_belt_raw": normalize_belt_status(raw.get("codriver_belt_raw", codriver_belt)),
        "driver_age": raw.get("driver_age") or "unknown",
        "driver_gender": raw.get("driver_gender") or "unknown",
        "codriver_age": raw.get("codriver_age") or "unknown",
        "codriver_gender": raw.get("codriver_gender") or "unknown",
        "driver_hand_raised": hand_raised,
        "driver_hand_side": hand_side,
        "codriver_hand_raised": codriver_raised,
        "codriver_hand_side": codriver_side if codriver_raised and codriver_side in ("left", "right", "both") else None,
        "belt_warning": belt_warn,
        "codriver_babyseat_present": (raw.get("codriver_babyseat_present")
            if type(raw.get("codriver_babyseat_present")) is bool else None),
        "driver_babyseat_present": (raw.get("driver_babyseat_present")
            if type(raw.get("driver_babyseat_present")) is bool else None),
        "front_pose": compact_pose,
    }


def _measure_pose_accel_px(frames: List[Dict[str, Any]]) -> Tuple[float, int]:
    """计算前排乘员上半身关键点 (0..10) 帧间二阶差分加速度均值 (px)，客观度量高频抖动毛刺能量。"""
    n = len(frames)
    if n < 3:
        return 0.0, 0
    total_acc = 0.0
    samples = 0
    for role in ("driver", "codriver"):
        for i in range(1, n - 1):
            p_prev = ((frames[i - 1].get("front_pose") or {}).get(role) or {}).get("points")
            p_curr = ((frames[i].get("front_pose") or {}).get(role) or {}).get("points")
            p_next = ((frames[i + 1].get("front_pose") or {}).get(role) or {}).get("points")
            if not (p_prev and p_curr and p_next):
                continue
            limit = min(11, len(p_prev), len(p_curr), len(p_next))
            for j in range(limit):
                a, b, c = p_prev[j], p_curr[j], p_next[j]
                if a and b and c:
                    ax = float(c[0] - 2 * b[0] + a[0])
                    ay = float(c[1] - 2 * b[1] + a[1])
                    total_acc += (ax * ax + ay * ay) ** 0.5
                    samples += 1
    if samples == 0:
        return 0.0, 0
    return total_acc / samples, samples


def despike_front_pose_frames(frames: List[Dict[str, Any]], window: int = 5) -> Dict[str, Optional[float]]:
    """
    对前排双席关键点序列执行「短缺口线性插值 + 5帧滑动中值去毛刺 + 零相位平滑」：
    在不改变真实抬手/转头动作轨迹的前提下，滤除姿态模型单帧热图次峰跳变毛刺，并返回滤波前后抖动对比指标。
    """
    raw_acc, raw_samples = _measure_pose_accel_px(frames)
    n = len(frames)
    if n < 3:
        return {
            "pose_raw_jitter_px": None,
            "pose_smooth_jitter_px": None,
            "pose_jitter_reduction_pct": None,
        }
    half = window // 2

    for role in ("driver", "codriver"):
        seq: List[Optional[List[Optional[List[int]]]]] = []
        for f in frames:
            fp = (f.get("front_pose") or {}).get(role)
            pts = fp.get("points") if (fp and isinstance(fp.get("points"), list)) else None
            seq.append([list(p) if p else None for p in pts] if pts else None)

        # 1. 对 <=4 帧的瞬时遮挡掉点做线性过渡补齐，防止单侧肩膀/鼻尖闪断引发参考系跳变
        for j in range(13):
            last_i: Optional[int] = None
            for i in range(n):
                pts = seq[i]
                val = pts[j] if (pts and j < len(pts)) else None
                if val is not None:
                    if last_i is not None and 1 < (i - last_i) <= 4:
                        p0 = seq[last_i][j]  # type: ignore[index]
                        gap = i - last_i
                        if p0 is not None:
                            for k in range(1, gap):
                                mid_pts = seq[last_i + k]
                                if mid_pts is not None and j < len(mid_pts):
                                    r = k / gap
                                    mid_pts[j] = [
                                        int(round(p0[0] + (val[0] - p0[0]) * r)),
                                        int(round(p0[1] + (val[1] - p0[1]) * r)),
                                    ]
                    last_i = i

        # 2. 5帧滑动中值去毛刺 + [0.25, 0.50, 0.25] 对称零相位平滑
        for j in range(13):
            mx: List[Optional[float]] = [None] * n
            my: List[Optional[float]] = [None] * n
            for i in range(n):
                if not seq[i] or j >= len(seq[i]) or seq[i][j] is None:  # type: ignore[arg-type]
                    continue
                xs, ys = [], []
                for w in range(max(0, i - half), min(n, i + half + 1)):
                    pw = seq[w]
                    if pw and j < len(pw) and pw[j] is not None:
                        xs.append(pw[j][0])
                        ys.append(pw[j][1])
                if xs:
                    mx[i] = float(statistics.median(xs))
                    my[i] = float(statistics.median(ys))

            for i in range(n):
                if mx[i] is None or my[i] is None or not seq[i] or j >= len(seq[i]):  # type: ignore[arg-type]
                    continue
                if 0 < i < n - 1 and mx[i - 1] is not None and mx[i + 1] is not None:
                    sx = 0.25 * mx[i - 1] + 0.50 * mx[i] + 0.25 * mx[i + 1]  # type: ignore[operator]
                    sy = 0.25 * my[i - 1] + 0.50 * my[i] + 0.25 * my[i + 1]  # type: ignore[operator]
                else:
                    sx, sy = mx[i], my[i]  # type: ignore[assignment]
                seq[i][j] = [int(round(sx)), int(round(sy))]  # type: ignore[index]

        for i, f in enumerate(frames):
            fp = (f.get("front_pose") or {}).get(role)
            if fp and seq[i] is not None:
                fp["points"] = seq[i]

    if raw_samples == 0:
        return {
            "pose_raw_jitter_px": None,
            "pose_smooth_jitter_px": None,
            "pose_jitter_reduction_pct": None,
        }
    smooth_acc, _ = _measure_pose_accel_px(frames)
    red_pct = round(max(0.0, (1.0 - smooth_acc / raw_acc) * 100.0), 1) if raw_acc > 1e-3 else 0.0
    return {
        "pose_raw_jitter_px": round(raw_acc, 2),
        "pose_smooth_jitter_px": round(smooth_acc, 2),
        "pose_jitter_reduction_pct": red_pct,
    }


def extract_events_and_intervals(frames: List[Dict[str, Any]], fps: float) -> Dict[str, Any]:
    """预计算时间轴告警热力区间与可点击跳转事件列表（先对骨骼序列做中值去毛刺并量化防抖抑制率）。"""
    jitter_stats = despike_front_pose_frames(frames, window=5)
    hand_intervals: List[Dict[str, Any]] = []
    belt_intervals: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []

    def build_intervals(flag_fn, kind: str, label: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        start_f: Optional[Dict[str, Any]] = None
        prev_f: Optional[Dict[str, Any]] = None
        step_dt = round(1.0 / max(fps, 1.0), 3)
        for f in frames:
            active = flag_fn(f)
            if active and start_f is None:
                start_f = f
            elif not active and start_f is not None and prev_f is not None:
                out.append({
                    "kind": kind,
                    "label": label,
                    "start_index": start_f["index"],
                    "end_index": prev_f["index"],
                    "start_time": start_f["time"],
                    "end_time": round(prev_f["time"] + step_dt, 3),
                    "duration": round(prev_f["time"] - start_f["time"] + step_dt, 2),
                })
                start_f = None
            prev_f = f
        if start_f is not None and prev_f is not None:
            out.append({
                "kind": kind,
                "label": label,
                "start_index": start_f["index"],
                "end_index": prev_f["index"],
                "start_time": start_f["time"],
                "end_time": round(prev_f["time"] + step_dt, 3),
                "duration": round(prev_f["time"] - start_f["time"] + step_dt, 2),
            })
        return out

    hand_intervals = build_intervals(lambda f: bool(f.get("driver_hand_raised")), "hand_alert", "主驾危险抬手")
    belt_intervals = build_intervals(lambda f: bool(f.get("belt_warning")), "belt_warn", "安全带异常")

    for iv in hand_intervals:
        events.append({
            "time": iv["start_time"],
            "end_time": iv["end_time"],
            "frame_index": iv["start_index"],
            "level": "danger",
            "title": "主驾抬手脱离方向盘告警",
            "detail": f"持续 {iv['duration']:.2f} 秒",
        })
    for iv in belt_intervals:
        if iv["duration"] >= 0.4:
            events.append({
                "time": iv["start_time"],
                "end_time": iv["end_time"],
                "frame_index": iv["start_index"],
                "level": "warning",
                "title": "前排安全带未规范系好",
                "detail": f"持续 {iv['duration']:.2f} 秒",
            })

    events.sort(key=lambda x: (0 if x["level"] == "danger" else 1, x["time"]))
    duration = 0.0
    if frames:
        duration = round(max(frames[-1]["time"] + 1.0 / max(fps, 1.0), len(frames) / max(fps, 1.0)), 2)

    return {
        "duration": duration,
        "frame_count": len(frames),
        "hand_intervals": hand_intervals,
        "belt_intervals": belt_intervals,
        "events": events[:24],
        **jitter_stats,
    }


class ShowcaseRepository:
    """统一管理内置回放片库与上传推理生成的测试片段。"""

    def __init__(self, showcase_dir: Path, uploads_dir: Path) -> None:
        self.showcase_dir = showcase_dir
        self.uploads_dir = uploads_dir
        self._packs_cache: Dict[str, Dict[str, Any]] = {}
        self._clips_cache: Dict[str, Dict[str, Any]] = {}

    def _load_pack(self, pack_name: str) -> Dict[str, Any]:
        if pack_name not in self._packs_cache:
            p = self.showcase_dir / pack_name
            if p.exists():
                with open(p, "r", encoding="utf-8") as fp:
                    self._packs_cache[pack_name] = json.load(fp)
            else:
                self._packs_cache[pack_name] = {}
        return self._packs_cache[pack_name]

    def get_clip_payload(self, clip_id: str) -> Optional[Dict[str, Any]]:
        if clip_id in self._clips_cache:
            return self._clips_cache[clip_id]

        # 1. 查找内置实测片段
        for meta in BUILTIN_CLIPS_META:
            if meta["id"] == clip_id:
                pack = self._load_pack(meta["source_pack"])
                entry = pack.get(meta["source_key"])
                if not entry:
                    return None
                video_file = f"{clip_id}.mp4"
                video_path = self.showcase_dir / video_file
                if not video_path.exists():
                    alt = str(entry.get("file", ""))
                    if alt.endswith(".mp4") and (self.showcase_dir / alt).exists():
                        video_file = alt
                        video_path = self.showcase_dir / alt
                    else:
                        return None
                fps = float(entry.get("fps") or 30.0)
                pose_size = list(entry.get("pose_size") or [1280, 720])
                raw_frames = entry.get("frames") or []
                norm_frames = [
                    normalize_frame(rf, i, fps, pose_size)
                    for i, rf in enumerate(raw_frames)
                ]
                # 裁剪导出的展示 MP4 从 0.0 秒起播，统一减去首帧偏移实现帧级零误差对齐
                if norm_frames:
                    t0 = norm_frames[0]["time"]
                    if t0 > 0.15:
                        for nf in norm_frames:
                            nf["time"] = round(max(0.0, nf["time"] - t0), 3)

                # 对历史导出帧统一采用升级版长窗口安全带滞回平滑、离盘手势复核与轨迹级性别多数锁定
                from .local_infer import BeltWeightedVoter, DriverHandTracker
                belt_win = max(15, int(round(fps * 1.25)))
                # Require 150 ms of stable shoulder-belt evidence before separating
                # conflicting bursts. Keep live and new upload voting independent.
                reconfirm = max(2, math.ceil(fps * .15))
                drv_voter = BeltWeightedVoter(belt_win, 0.68, reconfirm_frames=reconfirm)
                cod_voter = BeltWeightedVoter(belt_win, 0.68, reconfirm_frames=reconfirm)
                trackers = {role: DriverHandTracker(0.25) for role in ("driver", "codriver")}
                for rf, nf in zip(raw_frames, norm_frames):
                    for role, tracker in trackers.items():
                        pose = nf["front_pose"].get(role) or {}
                        raised, side = tracker.update(pose.get("points") or [], nf["time"])
                        if raised:
                            nf[f"{role}_hand_raised"] = True
                            nf[f"{role}_hand_side"] = nf[f"{role}_hand_side"] or side

                    if "driver_belt_raw" not in rf:
                        nf["driver_belt_raw"] = nf["driver_belt_status"]
                    # 当主驾抬手横跨胸前托头时，手臂自身会遮挡斜挎肩带，此时冻结系带状态防止遮挡误报未系带
                    if nf["driver_hand_raised"] and drv_voter.current == "fastened":
                        nf["driver_belt_status"] = "fastened"
                    else:
                        nf["driver_belt_status"] = drv_voter.update(nf["driver_belt_raw"], 0.85)

                    if "codriver_belt_raw" not in rf:
                        nf["codriver_belt_raw"] = nf["codriver_belt_status"]
                    nf["codriver_belt_status"] = cod_voter.update(nf["codriver_belt_raw"], 0.85)
                    nf["belt_warning"] = (
                        (nf["driver_present"] and nf["driver_belt_status"] in ("unfastened", "waist_only"))
                        or (nf["codriver_present"] and nf["codriver_belt_status"] in ("unfastened", "waist_only"))
                    )

                # 轨迹级年龄与性别多数投票锁定（要求至少 15% 帧检出有效正脸，避免墨镜遮挡偶发单帧噪点被放大）
                min_face_frames = max(4, int(len(norm_frames) * 0.15))
                for role in ("driver", "codriver"):
                    ages = [nf[f"{role}_age"] for nf in norm_frames if nf[f"{role}_age"] != "unknown"]
                    gens = [nf[f"{role}_gender"] for nf in norm_frames if nf[f"{role}_gender"] in ("male", "female")]
                    maj_age = collections.Counter(ages).most_common(1)[0][0] if len(ages) >= min_face_frames else "unknown"
                    maj_gen = collections.Counter(gens).most_common(1)[0][0] if len(gens) >= min_face_frames else "unknown"
                    for nf in norm_frames:
                        if nf[f"{role}_present"]:
                            nf[f"{role}_age"] = maj_age
                            nf[f"{role}_gender"] = maj_gen
                            nf[f"{role}_gender_unstable"] = False

                # 前排在位与骨骼短时防闪断保持（偶发漏检 <=3 帧时延续上一有效姿态，消除座椅与骨架闪烁）
                for role in ("driver", "codriver"):
                    last_pose = None
                    miss_streak = 0
                    for nf in norm_frames:
                        fp_role = (nf.get("front_pose") or {}).get(role)
                        if nf[f"{role}_present"] and fp_role and fp_role.get("points"):
                            last_pose = fp_role
                            miss_streak = 0
                        elif last_pose is not None and miss_streak < 3:
                            miss_streak += 1
                            nf[f"{role}_present"] = True
                            nf["front_pose"][role] = last_pose
                            if nf[f"{role}_belt_status"] == "unknown":
                                nf[f"{role}_belt_status"] = drv_voter.current if role == "driver" else cod_voter.current
                        else:
                            last_pose = None
                        nf["target_count"] = int(nf["driver_present"]) + int(nf["codriver_present"])

                summary = extract_events_and_intervals(norm_frames, fps)
                v_tag = video_path.stat().st_size
                payload = {
                    "id": clip_id,
                    "source": "builtin",
                    "title": meta["title"],
                    "tag": meta["tag"],
                    "summary": meta["summary"],
                    "video_url": f"/media/showcase/{video_file}?v={v_tag}",
                    "fps": fps,
                    "pose_size": pose_size,
                    "default_flip_seats": meta["default_flip_seats"],
                    **summary,
                    "frames": norm_frames,
                }
                self._clips_cache[clip_id] = payload
                return payload

        # 2. 查找用户上传并完成推理的片段
        up_json = self.uploads_dir / f"{clip_id}.json"
        if up_json.exists():
            with open(up_json, "r", encoding="utf-8") as fp:
                payload = json.load(fp)
            return payload

        return None

    def list_clips(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for meta in BUILTIN_CLIPS_META:
            payload = self.get_clip_payload(meta["id"])
            if not payload:
                continue
            items.append({
                "id": payload["id"],
                "source": "builtin",
                "title": payload["title"],
                "tag": payload["tag"],
                "summary": payload["summary"],
                "video_url": payload["video_url"],
                "fps": payload["fps"],
                "duration": payload["duration"],
                "frame_count": payload["frame_count"],
                "hand_alert_count": len(payload["hand_intervals"]),
                "belt_warn_count": len(payload["belt_intervals"]),
                "default_flip_seats": payload["default_flip_seats"],
            })

        if self.uploads_dir.exists():
            up_files = sorted(
                self.uploads_dir.glob("up_*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for jf in up_files:
                try:
                    with open(jf, "r", encoding="utf-8") as fp:
                        payload = json.load(fp)
                    items.append({
                        "id": payload["id"],
                        "source": "uploaded",
                        "title": payload.get("title", payload["id"]),
                        "tag": payload.get("tag", "上传实测 · 在线推理"),
                        "summary": payload.get("summary", "六模型逐帧推理生成"),
                        "video_url": payload["video_url"],
                        "fps": payload["fps"],
                        "duration": payload["duration"],
                        "frame_count": payload["frame_count"],
                        "hand_alert_count": len(payload.get("hand_intervals", [])),
                        "belt_warn_count": len(payload.get("belt_intervals", [])),
                        "default_flip_seats": payload.get("default_flip_seats", False),
                    })
                except Exception:
                    continue
        return items

    def resolve_media_file(self, category: str, filename: str) -> Optional[Path]:
        safe_name = os.path.basename(filename)
        if safe_name != filename or ".." in safe_name:
            return None
        base = self.showcase_dir if category == "showcase" else self.uploads_dir
        target = (base / safe_name).resolve()
        if not str(target).startswith(str(base.resolve())) or not target.is_file():
            return None
        return target
