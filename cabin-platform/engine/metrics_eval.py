"""
测试验证与评价指标体系独立模块（engine/metrics_eval.py）
对标欧洲新车安全评鉴协会座舱监测规范、GB 47955 乘员监测要求与《人工智能系统实训》课程要求，
提供「区间真值打标 + 十项核心指标自动逐帧核对 + 一键导出答辩汇总 CSV」：
1. 第一维 · 感知检出与细粒度分类精度：
   - 前排乘员检出率 (%)
   - 安全带三态分类准确率 (%)（区分规范斜挎 / 未系安全带 / 仅系腰带违规）
   - 乘员属性识别准确率 (%)（年龄段三分类 + 性别二分类）
2. 第二维 · 姿态关键点与时序稳定性：
   - 安全带滑窗投票跳变抑制率 (%)（对比单帧原始预测与滞回投票后的状态翻转下降比例）
   - 骨架防抖像素跳变抑制率 (%)（对比滤波前后关键点帧间二阶差分抖动像素下降比例）
3. 第三维 · 危险行为事件检出与时间响应：
   - 危险手势事件召回率 (%)
   - 危险区间时间交并比 tIoU (%)
   - 首次告警触发响应延迟 TTA (ms)
4. 第四维 · 负样本静默能力与边界鲁棒性：
   - 前排空座误报率 (%)（对标拒答准确率）
   - 常态驾驶误触发频率 FAR (次/分，对标幻觉率)
"""
from __future__ import annotations

import csv
import io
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
            "tester_note": "五模块全能综合总览（双人在位+系带对比+单手离盘告警+属性+语音）",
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


class MetricsEvaluator:
    def __init__(self, eval_dir: Path) -> None:
        self.eval_dir = eval_dir
        self.eval_dir.mkdir(parents=True, exist_ok=True)

    def _gt_path(self, clip_id: str) -> Path:
        safe = "".join(c for c in clip_id if c.isalnum() or c in ("-", "_"))
        return self.eval_dir / f"{safe}_gt.json"

    def load_ground_truth(self, clip_id: str) -> Optional[Dict[str, Any]]:
        p = self._gt_path(clip_id)
        if not p.exists():
            return None
        with open(p, "r", encoding="utf-8") as fp:
            return json.load(fp)

    def save_ground_truth(self, clip_id: str, gt: Dict[str, Any]) -> Dict[str, Any]:
        record = {
            "clip_id": clip_id,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "driver_present": gt.get("driver_present", True),
            "codriver_present": gt.get("codriver_present", False),
            "driver_belt": gt.get("driver_belt", "ignore"),
            "codriver_belt": gt.get("codriver_belt", "ignore"),
            "driver_age": gt.get("driver_age", "ignore"),
            "driver_gender": gt.get("driver_gender", "ignore"),
            "flip_seats": bool(gt.get("flip_seats", False)),
            "hand_intervals": gt.get("hand_intervals", []),
            "tester_note": str(gt.get("tester_note", ""))[:200],
        }
        with open(self._gt_path(clip_id), "w", encoding="utf-8") as fp:
            json.dump(record, fp, ensure_ascii=False, indent=2)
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
        flip_reduction = round((1.0 - voted_flips / raw_flips) * 100.0, 1) if raw_flips > 0 else (100.0 if voted_flips == 0 else 0.0)

        # 时序稳定性指标 2：骨架中值去毛刺与零相位平滑像素抖动抑制率（免真值可直接观测）
        pose_raw_px = clip_payload.get("pose_raw_jitter_px")
        pose_smooth_px = clip_payload.get("pose_smooth_jitter_px")
        pose_jitter_red = clip_payload.get("pose_jitter_reduction_pct")

        result: Dict[str, Any] = {
            "clip_id": clip_id,
            "title": clip_payload.get("title", clip_id),
            "frame_count": total_frames,
            "duration": clip_payload.get("duration", 0.0),
            "has_gt": gt is not None,
            "belt_raw_flips": raw_flips,
            "belt_voted_flips": voted_flips,
            "belt_flip_reduction_pct": flip_reduction,
            "pose_raw_jitter_px": pose_raw_px,
            "pose_smooth_jitter_px": pose_smooth_px,
            "pose_jitter_reduction_pct": pose_jitter_red,
            "predicted_hand_intervals": len(clip_payload.get("hand_intervals", [])),
        }

        if not gt:
            return result

        # 1. 乘员检出率 / 空座误报率
        drv_gt = bool(gt.get("driver_present", True))
        cod_gt = bool(gt.get("codriver_present", False))

        drv_pos = sum(1 for f in frames if bool(role_field(f, "driver", "present")))
        cod_pos = sum(1 for f in frames if bool(role_field(f, "codriver", "present")))

        occupant_hits, occupant_total = 0, 0
        empty_fp, empty_total = 0, 0

        if drv_gt:
            occupant_hits += drv_pos
            occupant_total += total_frames
        else:
            empty_fp += drv_pos
            empty_total += total_frames

        if cod_gt:
            occupant_hits += cod_pos
            occupant_total += total_frames
        else:
            empty_fp += cod_pos
            empty_total += total_frames

        occ_det_rate = round(occupant_hits / occupant_total * 100.0, 1) if occupant_total > 0 else None
        empty_fpr = round(empty_fp / empty_total * 100.0, 2) if empty_total > 0 else None

        # 2. 安全带三态分类准确率
        belt_hits, belt_total = 0, 0
        for role_name, gt_key in (("driver", "driver_belt"), ("codriver", "codriver_belt")):
            target_belt = gt.get(gt_key, "ignore")
            if target_belt and target_belt != "ignore":
                for f in frames:
                    if bool(role_field(f, role_name, "present")):
                        belt_total += 1
                        if role_field(f, role_name, "belt_status") == target_belt:
                            belt_hits += 1
        belt_acc = round(belt_hits / belt_total * 100.0, 1) if belt_total > 0 else None

        # 3. 年龄与性别属性准确率
        age_hits, age_total = 0, 0
        if gt.get("driver_age") and gt["driver_age"] != "ignore":
            for f in frames:
                v = role_field(f, "driver", "age")
                if v and v != "unknown":
                    age_total += 1
                    if v == gt["driver_age"]:
                        age_hits += 1
        age_acc = round(age_hits / age_total * 100.0, 1) if age_total > 0 else None

        gen_hits, gen_total = 0, 0
        if gt.get("driver_gender") and gt["driver_gender"] != "ignore":
            for f in frames:
                v = role_field(f, "driver", "gender")
                if v and v != "unknown":
                    gen_total += 1
                    if v == gt["driver_gender"]:
                        gen_hits += 1
        gen_acc = round(gen_hits / gen_total * 100.0, 1) if gen_total > 0 else None

        attr_vals = [x for x in (age_acc, gen_acc) if x is not None]
        attr_acc = round(sum(attr_vals) / len(attr_vals), 1) if attr_vals else None

        # 4. 危险手势事件级召回率、首次告警响应延迟与背景误触发次数
        gt_ivs = gt.get("hand_intervals") or []
        pred_ivs = clip_payload.get("hand_intervals") or []
        recalled = 0
        latencies_ms: List[float] = []

        for giv in gt_ivs:
            gs, ge = float(giv["start"]), float(giv["end"])
            matched_piv = None
            for piv in pred_ivs:
                ps, pe = float(piv["start_time"]), float(piv["end_time"])
                if min(ge, pe) - max(gs, ps) > 0.0:
                    matched_piv = piv
                    break
            if matched_piv is not None:
                recalled += 1
                lat = max(0.0, (float(matched_piv["start_time"]) - gs) * 1000.0)
                latencies_ms.append(lat)

        false_triggers = 0
        for piv in pred_ivs:
            ps, pe = float(piv["start_time"]), float(piv["end_time"])
            overlaps_any = any(
                (min(ge, pe) - max(gs, ps)) > -0.25
                for gs, ge in ((float(g["start"]), float(g["end"])) for g in gt_ivs)
            )
            if not overlaps_any:
                false_triggers += 1

        hand_recall = round(recalled / len(gt_ivs) * 100.0, 1) if gt_ivs else None
        avg_latency_ms = round(sum(latencies_ms) / len(latencies_ms), 0) if latencies_ms else None

        # 5. 时间交并比 tIoU (%) 与常态误触发频率 FAR (次/分)
        hand_tiou_pct: Optional[float] = None
        if gt_ivs or pred_ivs:
            inter_f = 0
            union_f = 0
            for f in frames:
                ft = float(f.get("time") or 0.0)
                in_gt = any(float(g["start"]) - 0.05 <= ft <= float(g["end"]) + 0.05 for g in gt_ivs)
                in_pr = bool(f.get("driver_hand_raised"))
                if in_gt and in_pr:
                    inter_f += 1
                if in_gt or in_pr:
                    union_f += 1
            if gt_ivs and union_f > 0:
                hand_tiou_pct = round(inter_f / union_f * 100.0, 1)

        dur_sec = max(float(clip_payload.get("duration") or 1.0), 0.5)
        gt_dur_sec = sum(max(0.0, float(g["end"]) - float(g["start"])) for g in gt_ivs)
        safe_dur_min = max((dur_sec - gt_dur_sec) / 60.0, 1.0 / 60.0)
        far_per_min = round(false_triggers / safe_dur_min, 2) if false_triggers > 0 else 0.0

        result.update({
            "gt": gt,
            "occupant_det_rate_pct": occ_det_rate,
            "empty_seat_fpr_pct": empty_fpr,
            "belt_accuracy_pct": belt_acc,
            "age_accuracy_pct": age_acc,
            "gender_accuracy_pct": gen_acc,
            "attr_accuracy_pct": attr_acc,
            "hand_interval_recall_pct": hand_recall,
            "hand_tiou_pct": hand_tiou_pct,
            "hand_false_triggers": false_triggers,
            "far_per_min": far_per_min,
            "first_alert_latency_ms": avg_latency_ms,
        })
        return result

    def export_summary_csv(self, repo: Any) -> str:
        """汇总所有已打标或内置片段评测指标，导出可直接贴入答辩报告的 UTF-8 BOM CSV。"""
        buf = io.StringIO()
        buf.write("\ufeff")
        writer = csv.writer(buf)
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
            "备注",
        ])
        for item in repo.list_clips():
            payload = repo.get_clip_payload(item["id"])
            if not payload:
                continue
            ev = self.evaluate_clip(payload)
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
                ev.get("belt_flip_reduction_pct", 0),
                fmt(ev.get("pose_raw_jitter_px")),
                fmt(ev.get("pose_smooth_jitter_px")),
                fmt(ev.get("pose_jitter_reduction_pct")),
                fmt(ev.get("hand_interval_recall_pct")),
                fmt(ev.get("hand_tiou_pct")),
                fmt(ev.get("hand_false_triggers")),
                fmt(ev.get("far_per_min")),
                fmt(ev.get("first_alert_latency_ms")),
                gt.get("tester_note", ""),
            ])
        return buf.getvalue()
