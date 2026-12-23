"""座舱十二项评测。座位占用同时报告检出率和空座误报率，分母为零时返回 None。"""
from __future__ import annotations

import csv
import hashlib
import io
import os
import tempfile
import threading
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


def seed_default_ground_truths(eval_dir: Path) -> None:
    """初始化五段正视座舱基准视频的标准真值（测试组可直接在网页修改或新增上传视频真值）。"""
    eval_dir.mkdir(parents=True, exist_ok=True)
    presets = {
        "driver-gesture": {
            "clip_id": "driver-gesture",
            "updated_at": "2026-12-08 16:00:00",
            "driver_present": True,
            "codriver_present": True,
            "driver_belt": "fastened",
            "codriver_belt": "ignore",
            "driver_age": "18-100",
            "driver_gender": "male",
            "flip_seats": False,
            "hand_intervals": [{"start": 0.5, "end": 0.7}, {"start": 1.0, "end": 1.8}],
            "tester_note": "双人入座与抬手测试（双席在座、系带对比、单手离盘告警、乘员属性与语音提醒）",
        },
        "front-alert": {
            "clip_id": "front-alert",
            "updated_at": "2026-12-08 16:00:00",
            "driver_present": True,
            "codriver_present": False,
            "driver_belt": "fastened",
            "codriver_belt": "ignore",
            "driver_age": "18-100",
            "driver_gender": "male",
            "flip_seats": False,
            "hand_intervals": [{"start": 3.4, "end": 33.5}],
            "tester_note": "车载红外广角主驾持续抬手扶头危险姿态正样本",
        },
        "lap": {
            "clip_id": "lap",
            "updated_at": "2026-12-08 16:00:00",
            "driver_present": True,
            "codriver_present": True,
            "driver_belt": "fastened",
            "codriver_belt": "waist_only",
            "driver_age": "18-100",
            "driver_gender": "male",
            "flip_seats": False,
            "hand_intervals": [],
            "tester_note": "安全带三态细分难点：主驾规范斜挎 vs 副驾仅系腰带违规",
        },
        "female-single": {
            "clip_id": "female-single",
            "updated_at": "2026-12-08 16:20:00",
            "driver_present": True,
            "codriver_present": False,
            "driver_belt": "unfastened",
            "codriver_belt": "ignore",
            "driver_age": "18-100",
            "driver_gender": "female",
            "flip_seats": False,
            "hand_intervals": [],
            "tester_note": "车载红外广角女性主驾动态握盘未系带+空副驾+后排乘员几何隔离",
        },
        "empty": {
            "clip_id": "empty",
            "updated_at": "2026-12-08 16:00:00",
            "driver_present": False,
            "codriver_present": False,
            "driver_belt": "ignore",
            "codriver_belt": "ignore",
            "driver_age": "ignore",
            "driver_gender": "ignore",
            "flip_seats": False,
            "hand_intervals": [],
            "tester_note": "前排双真皮空座+后排坐人抗干扰零误报负样本基线",
        },
    }
    for retired in ("front-pair", "face-pair", "front-face", "front-control", "single-front"):
        (eval_dir / f"{retired}_gt.json").unlink(missing_ok=True)
    for cid, data in presets.items():
        target = eval_dir / f"{cid}_gt.json"
        need_write = not target.exists()
        if not need_write:
            try:
                old_ts = str(json.loads(target.read_text("utf-8")).get("updated_at", ""))
                need_write = old_ts.startswith("2026-12-07")
            except Exception:
                need_write = True
        if need_write:
            with open(target, "w", encoding="utf-8") as fp:
                json.dump(data, fp, ensure_ascii=False, indent=2)


def _count_flips(seq: List[str]) -> int:
    valid = [s for s in seq if s and s != "unknown"]
    if len(valid) < 2:
        return 0
    return sum(1 for i in range(1, len(valid)) if valid[i] != valid[i - 1])


ROLES = ("driver", "codriver")
BELTS = ("fastened", "unfastened", "waist_only")
BELT_NAMES = ("规范系好", "未系", "仅腰带")
SEAT_COUNTS = ("occupied", "detected", "empty", "false_occupied",
               "age_hits", "age_total", "gender_hits", "gender_total")


def _pct(hits, total):
    return round(100 * hits / total, 2) if total else None


def _belt_scores(matrix):
    """行是真值，前三列是三态预测，末列保留未输出的漏判。先合并计数再算 F1。"""
    support = [sum(row) for row in matrix]
    predicted = [sum(row[k] for row in matrix) for k in range(3)]
    diagonal = [matrix[k][k] for k in range(3)]
    denom = [support[k] + predicted[k] for k in range(3)]
    macro = None
    if all(support):
        macro = round(sum(200 * diagonal[k] / denom[k] for k in range(3)) / 3, 2)
    return {
        "belt_matrix": matrix,
        "belt_support": support,
        "belt_recall_pct": [_pct(diagonal[k], support[k]) for k in range(3)],
        "belt_f1_pct": [_pct(2 * diagonal[k], denom[k]) for k in range(3)],
        "belt_hits": sum(diagonal), "belt_total": sum(support),
        "belt_accuracy_pct": _pct(sum(diagonal), sum(support)),
        "belt_macro_f1_pct": macro,
        "waist_as_fastened_pct": _pct(matrix[2][0], support[2]),
    }


def mirrored_hand_intervals(clip):
    """交换座位时，网页回放与评测共用原副驾的连续抬手区间。"""
    intervals = []
    start = None
    frames = clip["frames"]
    for i, frame in enumerate(frames):
        if frame.get("codriver_hand_raised"):
            if start is None:
                start = i
        elif start is not None:
            intervals.append({"start_index": start, "start_time": frames[start]["time"], "end_time": frame["time"]})
            start = None
    if start is not None:
        intervals.append({"start_index": start, "start_time": frames[start]["time"], "end_time": clip["duration"]})
    return intervals


def _hand_counts(clip, gt):
    """按主驾告警起点做一对一匹配。TTA 和 tIoU 保留原来的逐片定义。"""
    frames = clip["frames"]
    duration = float(clip.get("duration") or 0)
    refs = sorted((float(iv["start"]), float(iv["end"])) for iv in gt.get("hand_intervals") or [])
    flip = gt.get("flip_seats")
    flag = "codriver_hand_raised" if flip else "driver_hand_raised"
    events = mirrored_hand_intervals(clip) if flip else clip.get("hand_intervals") or []
    predictions = sorted((float(iv["start_time"]), float(iv["end_time"])) for iv in events)

    matched = set()
    false_triggers = 0
    for onset, _ in predictions:
        # 同一真值内重复告警只降低精确率，不重复计入正常时段的误报。
        inside = False
        for i, (a, b) in enumerate(refs):
            if a <= onset < b:
                inside = True
                if i not in matched:
                    matched.add(i)
                    break
        if not inside and gt.get("driver_present", True) and 0 <= onset < duration:
            false_triggers += 1

    # 旧版标注可能相互重叠，按区间并集计算有效正常时长。
    covered = last = 0.0
    latencies = []
    for a, b in refs:
        covered += max(0, min(b, duration) - max(last, a))
        last = max(last, b)
        first = next((s for s, e in predictions if min(b, e) > max(a, s)), None)
        if first is not None:
            latencies.append(max(0, first - a) * 1000)
    inter = union = 0
    for frame in frames:
        t = float(frame.get("time") or 0)
        labelled = any(a - 0.05 <= t <= b + 0.05 for a, b in refs)
        raised = bool(frame.get(flag))
        inter += int(labelled and raised)
        union += int(labelled or raised)
    return {
        "gt_hand_intervals": len(refs), "predicted_hand_intervals": len(predictions),
        "hand_hits": len(matched), "hand_false_triggers": false_triggers,
        "normal_seconds": round(max(0, duration - covered), 6) if gt.get("driver_present", True) else 0,
        "hand_intersection_frames": inter, "hand_union_frames": union,
        "latency_sum_ms": sum(latencies), "latency_count": len(latencies),
    }


def _scores(rows):
    """单片和测试集共用统计口径，跨片段不连接事件或翻转序列。"""
    totals = {key: sum(row[key] for row in rows) for key in (
        "belt_raw_flips", "belt_voted_flips", "gt_hand_intervals", "predicted_hand_intervals",
        "hand_hits", "hand_false_triggers", "normal_seconds", "hand_intersection_frames",
        "hand_union_frames", "latency_sum_ms", "latency_count",
    )}
    matrix = [[sum(r["belt_matrix"][i][j] for r in rows) for j in range(4)] for i in range(3)]
    seats = {role: {key: sum(r["seat_counts"][role][key] for r in rows) for key in SEAT_COUNTS}
             for role in ROLES}
    counts = {key: sum(s[key] for s in seats.values()) for key in SEAT_COUNTS}
    for seat in [*seats.values(), counts]:
        seat["occupant_det_rate_pct"] = _pct(seat["detected"], seat["occupied"])
        seat["empty_seat_fpr_pct"] = _pct(seat["false_occupied"], seat["empty"])
        for attr in ("age", "gender"):
            seat[attr + "_accuracy_pct"] = _pct(seat[attr + "_hits"], seat[attr + "_total"])
    attr_hits = counts["age_hits"] + counts["gender_hits"]
    attr_total = counts["age_total"] + counts["gender_total"]
    raw = totals["belt_raw_flips"]
    hits, n_gt = totals["hand_hits"], totals["gt_hand_intervals"]
    seconds = round(totals["normal_seconds"], 6)
    n_latency = totals["latency_count"]
    return {
        **totals, **counts, **_belt_scores(matrix), "seat_counts": seats,
        "attr_hits": attr_hits, "attr_total": attr_total,
        "attr_accuracy_pct": _pct(attr_hits, attr_total),
        "belt_flip_reduction_pct": _pct(raw - totals["belt_voted_flips"], raw),
        "hand_interval_recall_pct": _pct(hits, n_gt),
        "hand_interval_precision_pct": _pct(hits, totals["predicted_hand_intervals"]),
        "hand_tiou_pct": _pct(totals["hand_intersection_frames"], totals["hand_union_frames"]) if n_gt else None,
        "first_alert_latency_ms": round(totals["latency_sum_ms"] / n_latency) if n_latency else None,
        "normal_seconds": seconds,
        "far_per_min": round(totals["hand_false_triggers"] * 60 / seconds, 2) if seconds else None,
    }


class AnnotationConflict(Exception):
    """另一位标注者已更新同一片段。"""


def _revision(gt):
    return hashlib.sha256(json.dumps(gt, sort_keys=True).encode()).hexdigest()


def validate_annotation(gt, duration):
    if not isinstance(gt, dict):
        raise ValueError("无效的真值数据")
    for key in ("driver_present", "codriver_present", "flip_seats"):
        if key in gt and not isinstance(gt[key], bool):
            raise ValueError("座位状态和镜像标志须为布尔值")
    for role in ROLES:
        for field, choices in (("belt", BELTS), ("age", ("0-6", "8-16", "18-100")), ("gender", ("male", "female"))):
            if gt.get(f"{role}_{field}", "ignore") not in (*choices, "ignore"):
                raise ValueError("无效的安全带、年龄或性别标签")
    intervals = gt.get("hand_intervals", [])
    if not isinstance(intervals, list) or not all(
        isinstance(iv, dict)
        and all(type(iv.get(k)) in (float, int) for k in ("start", "end"))
        and 0 <= iv["start"] < iv["end"] <= duration
        for iv in intervals
    ):
        raise ValueError("无效的抬手区间")
    if intervals and not gt.get("driver_present", True):
        raise ValueError("主驾为空座，请先移除抬手区间或修正在座状态")
    ordered = sorted(intervals, key=lambda iv: iv["start"])
    if any(a["end"] > b["start"] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("抬手区间重复或重叠，请先调整起止时间")


class MetricsEvaluator:
    def __init__(self, eval_dir: Path) -> None:
        self._gt_lock = threading.RLock()
        self.eval_dir = eval_dir
        self.eval_dir.mkdir(parents=True, exist_ok=True)

    def _gt_path(self, clip_id: str) -> Path:
        safe = "".join(c for c in clip_id if c.isalnum() or c in ("-", "_"))
        return self.eval_dir / f"{safe}_gt.json"

    def load_ground_truth(self, clip_id: str) -> Optional[Dict[str, Any]]:
        p = self._gt_path(clip_id)
        # Windows 上读取期间替换同一文件可能失败，读写共用可重入锁。
        with self._gt_lock:
            if not p.exists():
                return None
            with open(p, "r", encoding="utf-8") as fp:
                return json.load(fp)

    def save_ground_truth(self, clip_id: str, gt: Dict[str, Any]) -> Dict[str, Any]:
        with self._gt_lock:
            previous = self.load_ground_truth(clip_id)
            if "gt_revision" in gt and gt["gt_revision"] != _revision(previous):
                raise AnnotationConflict("此片段已被其他页面更新，请重新选择片段并核对真值")
            return self._write_record(clip_id, gt, previous or {})

    def _write_record(self, clip_id, gt, previous):
        record = {
            "clip_id": clip_id,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "driver_present": gt.get("driver_present", True),
            "codriver_present": gt.get("codriver_present", False),
            "driver_belt": gt.get("driver_belt", "ignore"),
            "codriver_belt": gt.get("codriver_belt", "ignore"),
            "driver_age": gt.get("driver_age", "ignore"),
            "driver_gender": gt.get("driver_gender", "ignore"),
            "codriver_age": gt.get("codriver_age", previous.get("codriver_age", "ignore")),
            "codriver_gender": gt.get("codriver_gender", previous.get("codriver_gender", "ignore")),
            "flip_seats": bool(gt.get("flip_seats", False)),
            "hand_intervals": sorted(gt.get("hand_intervals", []), key=lambda iv: iv["start"]),
            "tester_note": str(gt.get("tester_note", previous.get("tester_note", "")))[:200],
        }
        # 汇总与 CSV 可并发读取，仅在整份 JSON 写完后替换文件。
        fd, path = tempfile.mkstemp(dir=self.eval_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                json.dump(record, fp, ensure_ascii=False, indent=2)
            os.replace(path, self._gt_path(clip_id))
        finally:
            Path(path).unlink(missing_ok=True)
        return record

    def evaluate_clip(self, clip_payload: Dict[str, Any], gt: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        clip_id = clip_payload["id"]
        if gt is None:
            gt = self.load_ground_truth(clip_id)

        frames: List[Dict[str, Any]] = clip_payload.get("frames") or []
        total_frames = len(frames)
        if total_frames == 0:
            return {"clip_id": clip_id, "has_gt": gt is not None, "frame_count": 0}

        flip = bool(gt.get("flip_seats", False)) if gt else False

        def role_field(f: Dict[str, Any], role: str, suffix: str) -> Any:
            actual_role = ("codriver" if role == "driver" else "driver") if flip else role
            return f.get(f"{actual_role}_{suffix}")

        # 时序稳定性指标 1：滑窗投票前后安全带跳变次数与抑制率（免真值可直接观测）
        drv_raw_seq = [role_field(f, "driver", "belt_raw") for f in frames]
        drv_vot_seq = [role_field(f, "driver", "belt_status") for f in frames]
        cod_raw_seq = [role_field(f, "codriver", "belt_raw") for f in frames]
        cod_vot_seq = [role_field(f, "codriver", "belt_status") for f in frames]

        raw_flips = _count_flips(drv_raw_seq) + _count_flips(cod_raw_seq)
        voted_flips = _count_flips(drv_vot_seq) + _count_flips(cod_vot_seq)
        flip_reduction = _pct(raw_flips - voted_flips, raw_flips)

        # 时序稳定性指标 2：骨架中值去毛刺与零相位平滑像素抖动抑制率（免真值可直接观测）
        pose_raw_px = clip_payload.get("pose_raw_jitter_px")
        pose_smooth_px = clip_payload.get("pose_smooth_jitter_px")
        pose_jitter_red = clip_payload.get("pose_jitter_reduction_pct") if pose_raw_px else None

        result: Dict[str, Any] = {
            "clip_id": clip_id,
            "title": clip_payload.get("title", clip_id),
            "frame_count": total_frames,
            "duration": clip_payload.get("duration", 0.0),
            "has_gt": gt is not None,
            "gt_revision": _revision(gt),
            "belt_raw_flips": raw_flips,
            "belt_voted_flips": voted_flips,
            "belt_flip_reduction_pct": flip_reduction,
            "pose_raw_jitter_px": pose_raw_px,
            "pose_smooth_jitter_px": pose_smooth_px,
            "pose_jitter_reduction_pct": pose_jitter_red,
            "predicted_hand_intervals": len(clip_payload.get("hand_intervals", [])),
        }

        if gt is None:
            return result

        seats = {role: dict.fromkeys(SEAT_COUNTS, 0) for role in ROLES}
        matrix = [[0] * 4 for _ in BELTS]
        for role, counts in seats.items():
            occupied = bool(gt.get(role + "_present", role == "driver"))
            target = gt.get(role + "_belt")
            for frame in frames:
                present = bool(role_field(frame, role, "present"))
                if not occupied:
                    counts["empty"] += 1
                    counts["false_occupied"] += int(present)
                    continue
                counts["occupied"] += 1
                counts["detected"] += int(present)
                if not present:
                    continue
                if target in BELTS:
                    output = role_field(frame, role, "belt_status")
                    matrix[BELTS.index(target)][BELTS.index(output) if output in BELTS else 3] += 1
                for attr in ("age", "gender"):
                    expected = gt.get(role + "_" + attr)
                    actual = role_field(frame, role, attr)
                    if expected and expected != "ignore" and actual and actual != "unknown":
                        counts[attr + "_total"] += 1
                        counts[attr + "_hits"] += int(actual == expected)

        result.update(gt=gt, seat_counts=seats, belt_matrix=matrix)
        result.update(_hand_counts(clip_payload, gt))
        result.update(_scores([result]))
        return result

    def _evaluations(self, repo):
        for item in repo.list_clips():
            payload = repo.get_clip_payload(item["id"])
            if payload and payload.get("frames"):
                yield self.evaluate_clip(payload)

    def summarize(self, evaluations):
        rows = [r for r in evaluations if r.get("has_gt") and r.get("frame_count")]
        jitter = [r["pose_jitter_reduction_pct"] for r in rows if r["pose_jitter_reduction_pct"] is not None]
        return {
            "clip_id": "summary", "title": "已标注片段汇总", "clip_count": len(rows),
            "has_gt": bool(rows), "frame_count": sum(r["frame_count"] for r in rows),
            "duration": round(sum(r["duration"] for r in rows), 3),
            "pose_reduction_range": [min(jitter), max(jitter)] if jitter else None,
            **_scores(rows),
        }

    def evaluate_summary(self, repo):
        return self.summarize(self._evaluations(repo))

    def export_summary_csv(self, repo: Any) -> str:
        """汇总所有已打标或内置片段评测指标，导出可直接贴入答辩报告的 UTF-8 BOM CSV。"""
        buf = io.StringIO()
        buf.write("\ufeff")
        writer = csv.writer(buf)
        extra = {
            "belt_macro_f1_pct": "安全带三态Macro-F1(%)",
            "waist_as_fastened_pct": "仅腰带误判为规范系好率(%)",
            "hand_interval_precision_pct": "危险手势事件精确率(%)",
            "detected": "检出数", "occupied": "在座数", "false_occupied": "空座误报数", "empty": "空座数",
            "belt_hits": "三态判对数", "belt_total": "三态参评数",
            "attr_hits": "属性判对数", "attr_total": "属性参评数",
            "hand_hits": "匹配事件数", "gt_hand_intervals": "真值事件数",
            "predicted_hand_intervals": "预测事件数", "normal_seconds": "正常时长(秒)",
            "hand_intersection_frames": "交集帧数", "hand_union_frames": "并集帧数",
            "latency_count": "TTA样本数", "clip_count": "汇总片段数",
        }
        seat_columns = dict(zip(SEAT_COUNTS, ("在座数", "检出数", "空座数", "空座误报数",
                                              "年龄判对数", "年龄参评数", "性别判对数", "性别参评数")))
        writer.writerow([
            "片段编号",
            "场景名称",
            "总帧数",
            "时长(秒)",
            "已录入真值",
            "前排乘员检出率(%)",
            "前排空座误报率(%)",
            "安全带三态准确率(%)",
            "属性综合准确率(%)",
            "年龄准确率(%)",
            "性别准确率(%)",
            "投票前跳变次数",
            "投票后跳变次数",
            "安全带投票跳变抑制率(%)",
            "滤波前骨架抖动(px)",
            "滤波后骨架抖动(px)",
            "骨架防抖跳变抑制率(%)",
            "危险手势事件召回率(%)",
            "危险区间时间交并比tIoU(%)",
            "误触发次数",
            "常态误触发频率FAR(次/分)",
            "首次响应延迟TTA(ms)",
            "备注", *extra.values(),
            *(name + field for name in ("主驾", "副驾") for field in seat_columns.values()),
            *(a + "→" + b for a in BELT_NAMES for b in (*BELT_NAMES, "未输出")),
            *(a + b for a in BELT_NAMES for b in ("样本数", "召回率(%)", "F1(%)")),
            "分片骨架抑制率最小值(%)", "分片骨架抑制率最大值(%)",
        ])
        rows = list(self._evaluations(repo))
        for ev in [*rows, self.summarize(rows)]:
            matrix = ev.get("belt_matrix", [[None] * 4 for _ in BELTS])
            gt = ev.get("gt") or {}
            fmt = lambda v: "-" if v is None else str(v)
            writer.writerow([
                ev["clip_id"],
                ev["title"],
                ev["frame_count"],
                ev["duration"],
                "是" if ev["has_gt"] else "否",
                fmt(ev.get("occupant_det_rate_pct")),
                fmt(ev.get("empty_seat_fpr_pct")),
                fmt(ev.get("belt_accuracy_pct")),
                fmt(ev.get("attr_accuracy_pct")),
                fmt(ev.get("age_accuracy_pct")),
                fmt(ev.get("gender_accuracy_pct")),
                ev.get("belt_raw_flips", 0),
                ev.get("belt_voted_flips", 0),
                fmt(ev.get("belt_flip_reduction_pct")),
                fmt(ev.get("pose_raw_jitter_px")),
                fmt(ev.get("pose_smooth_jitter_px")),
                fmt(ev.get("pose_jitter_reduction_pct")),
                fmt(ev.get("hand_interval_recall_pct")),
                fmt(ev.get("hand_tiou_pct")),
                fmt(ev.get("hand_false_triggers")),
                fmt(ev.get("far_per_min")),
                fmt(ev.get("first_alert_latency_ms")),
                gt.get("tester_note", ""),
                *(fmt(ev.get(k)) for k in extra),
                *(fmt(ev.get("seat_counts", {}).get(role, {}).get(k)) for role in ROLES for k in seat_columns),
                *(fmt(n) for row in matrix for n in row),
                *(fmt(ev[k][i]) if k in ev else "-" for i in range(3)
                  for k in ("belt_support", "belt_recall_pct", "belt_f1_pct")),
                *(ev.get("pose_reduction_range") or ["-", "-"]),
            ])
        return buf.getvalue()
