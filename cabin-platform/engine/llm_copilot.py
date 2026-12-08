"""
大模型介入组独立扩展模块（engine/llm_copilot.py）
接口契约：POST /api/copilot/analyze
输入：当前帧座舱结构化遥测 + 近3秒滑窗历史摘要 + 可选画面截图 Base64
输出：风险等级、场景语义研判、主动语音播报话术、处置建议
支持环境变量配置 OpenAI 兼容多模态接口（CABIN_LLM_BASE_URL / CABIN_LLM_API_KEY / CABIN_LLM_MODEL）；
未配置外部密钥时自动启用座舱规则语义研判基线，保证全站离线与演示开箱即用。
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Dict, List

from .contract import AGE_LABEL_ZH, BELT_LABEL_ZH, GENDER_LABEL_ZH


def _rule_based_copilot(frame: Dict[str, Any], recent_events: List[Dict[str, Any]], flip_seats: bool) -> Dict[str, Any]:
    drv_role = "codriver" if flip_seats else "driver"
    cod_role = "driver" if flip_seats else "codriver"

    drv_present = bool(frame.get(f"{drv_role}_present"))
    cod_present = bool(frame.get(f"{cod_role}_present"))
    drv_belt = frame.get(f"{drv_role}_belt_status", "unknown")
    cod_belt = frame.get(f"{cod_role}_belt_status", "unknown")
    hand_alert = bool(frame.get("driver_hand_raised"))
    cod_hand = bool(frame.get("codriver_hand_raised"))
    babyseat = bool(frame.get("codriver_babyseat_present"))

    risk_level = "normal"
    risk_label = "座舱态势平稳"
    reasons: List[str] = []
    actions: List[str] = []
    voice_prompt = "当前座舱乘员姿态与约束系统状态正常，请保持专注驾驶。"

    if hand_alert:
        risk_level = "danger"
        risk_label = "主驾手部脱离方向盘告警"
        reasons.append("主驾手腕抬升幅度或头手距离突破安全阈值并持续超过 0.25 秒")
        actions.append("立即通过座舱仪表高亮与语音提示驾驶员双手回握方向盘")
        voice_prompt = "请注意，检测到您手部持续离开方向盘，请及时恢复规范握姿。"

    if drv_present and drv_belt in ("unfastened", "waist_only"):
        if risk_level != "danger":
            risk_level = "warning"
            risk_label = "主驾安全带佩戴异常"
        reasons.append(f"主驾安全带当前处于「{BELT_LABEL_ZH.get(drv_belt, drv_belt)}」状态")
        actions.append("触发主驾安全带声光提醒，核验斜挎织带是否规范锁止")
        if not hand_alert:
            voice_prompt = "主驾安全带尚未规范系好，请将肩带与腰带完整扣合。"

    if cod_present and cod_belt in ("unfastened", "waist_only"):
        if risk_level == "normal":
            risk_level = "warning"
            risk_label = "副驾乘员未系安全带"
        reasons.append(f"副驾乘员已落座，安全带状态为「{BELT_LABEL_ZH.get(cod_belt, cod_belt)}」")
        actions.append("联动副驾侧屏弹出系带提示卡片")
        if risk_level == "warning" and drv_belt == "fastened":
            voice_prompt = "检测到副驾乘客未规范佩戴安全带，请提醒乘客系好安全带。"

    if babyseat:
        reasons.append("前排识别到儿童安全座椅目标，需核验反向安装与气囊抑制策略")
        actions.append("建议核查副驾正面安全气囊关闭状态")

    if not drv_present and not cod_present:
        risk_label = "空座待机状态"
        reasons.append("前排主副驾分区均未检测到乘员入座")
        actions.append("维持低功耗周期巡检模式")
        voice_prompt = "座舱前排当前无人入座，视觉监测处于待机巡检状态。"
    elif not reasons:
        drv_desc = f"主驾({AGE_LABEL_ZH.get(frame.get(f'{drv_role}_age', 'unknown'), '待识别')}·{GENDER_LABEL_ZH.get(frame.get(f'{drv_role}_gender', 'unknown'), '待识别')})"
        reasons.append(f"{drv_desc}姿态稳定，7帧加权安全带状态无跳变")
        if cod_present:
            reasons.append("副驾乘员在位，双人分区追踪正常")
        actions.append("无需主动打断，保持静默伴随监测")

    return {
        "provider": "本地规则研判基线（可无缝接入多模态大模型）",
        "risk_level": risk_level,
        "risk_label": risk_label,
        "voice_prompt": voice_prompt,
        "reasons": reasons,
        "actions": actions,
        "recent_event_count": len(recent_events),
    }


def analyze_cockpit_context(payload: Dict[str, Any]) -> Dict[str, Any]:
    frame = payload.get("frame") or {}
    recent_events = payload.get("recent_events") or []
    flip_seats = bool(payload.get("flip_seats", False))

    api_key = os.environ.get("CABIN_LLM_API_KEY", "").strip()
    base_url = os.environ.get("CABIN_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("CABIN_LLM_MODEL", "gpt-4o-mini").strip()

    baseline = _rule_based_copilot(frame, recent_events, flip_seats)
    if not api_key:
        return baseline

    prompt = (
        "你是智能座舱安全交互研判助手。请根据以下单帧监测遥测与近期告警记录，"
        "用简洁中文返回 JSON（包含 risk_level[normal|warning|danger], risk_label, voice_prompt, reasons[数组], actions[数组]）：\n"
        + json.dumps({"frame": {k: v for k, v in frame.items() if k != "front_pose"}, "events": recent_events[:5]}, ensure_ascii=False)
    )
    req_body = json.dumps({
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 320,
    }).encode("utf-8")

    try:
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return {
            "provider": f"大模型实时研判 ({model})",
            "risk_level": parsed.get("risk_level", baseline["risk_level"]),
            "risk_label": parsed.get("risk_label", baseline["risk_label"]),
            "voice_prompt": parsed.get("voice_prompt", baseline["voice_prompt"]),
            "reasons": parsed.get("reasons") or baseline["reasons"],
            "actions": parsed.get("actions") or baseline["actions"],
            "recent_event_count": len(recent_events),
        }
    except Exception:
        return baseline
