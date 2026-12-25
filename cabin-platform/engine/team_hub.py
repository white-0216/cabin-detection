"""
四大板块研发协作与迭代追踪模块（engine/team_hub.py）
采用四区清晰分层结构，支持四个板块零代码冲突并行协作：
1. 【当前已实现基线】（只读客观基线事实 + 专属负责代码领地）
2. 【初步参考方向】（弱提示启发胶囊，明确标注“仅供参考，具体方案由本组自主决定”，点击可一键采纳）
3. 【本组自主计划栏】（初始默认完全为空！组员自由新建、认领、勾选完成或删除）
4. 【代码提交与历次更新流】（自动读取本地/关联 Git 仓库提交记录并按文件目录归入对应板块，同时支持网页追加实验结论/非代码进展，只追加不覆盖）
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA_VERSION = 8
GITHUB_REPO_URL = "https://github.com/white-0216/cabin-detection"
GITHUB_README_BASE = f"{GITHUB_REPO_URL}/blob/main/cabin-platform/README.md"
GITHUB_PROGRESS_FORM_URL = f"{GITHUB_REPO_URL}/issues/new?template=01-progress-update.yml"

V7_METRICS = {
    "pi_fps": "单人 ~30 FPS · 4.77 W (5.75 FPS/W)",
    "testing": "12 项指标 · 五段回放 Macro-F1 93.64%",
    "llm": "本地规则兜底 (<2 ms) · 跃迁触发已接入",
    "frontend": "双视口 AR+孪生同步 · 实时功率/能效仪表"
}

DEFAULT_TEAM_GROUPS: List[Dict[str, Any]] = [
    {
        "id": "pi_fps",
        "title": "01 · 树莓派帧率与功耗",
        "files": "engine/local_infer.py · engine/accel_backends.py · engine/pi_bridge.py",
        "readme_url": f"{GITHUB_README_BASE}#module-01",
        "discuss_num": 26,
        "discuss_url": f"{GITHUB_REPO_URL}/issues/26",
        "progress_form_url": GITHUB_PROGRESS_FORM_URL,
        "file_links": [
            {"label": "engine/local_infer.py", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/engine/local_infer.py"},
            {"label": "engine/accel_backends.py", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/engine/accel_backends.py"},
            {"label": "engine/pi_bridge.py", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/engine/pi_bridge.py"},
        ],
        "metric_value": "单人约 30 FPS · 双人约 16 FPS · 能效 FPS/W",
        "walkthrough": "在车载屏选择「实时摄像头推理」，分别观察单人和双人入座。记录后端档位与帧率，勿用回放帧率代替。",
        "done_items": [
            "树莓派 5 用 USB 摄像头采集，自动识别视频设备节点。",
            "CPU 高精档对主副驾连续推理，两个席位均保留姿态估计。",
            "实拍页显示推理耗时、板载功率与能效。帧率为指定片段的历史测量值。",
        ],
        "ref_directions": [
            "确认主驾位置与画面方向",
            "记录双人稳态帧率和推理耗时",
            "暂停采集并确认设备释放",
        ],
        "custom_plans": [],
        "updates": [
            {
                "id": "git_ace1683",
                "time": "2026-12-23 12:15",
                "ref": "git:ace1683",
                "metric": "单人约 30 FPS · 双人约 16 FPS · 能效 FPS/W",
                "summary": "树莓派本机支持实时抓拍与基准回放切换，实拍视觉复核需单独授权。",
                "source": "git",
            },
            {
                "id": "upd_pmic_20261216",
                "time": "2026-12-16 18:20",
                "ref": "pmic-v4l2",
                "metric": "4.77 W · 5.75 FPS/W",
                "summary": "接入树莓派 5 板载 DA9091 PMIC 12 路轨实时功率与能效比遥测（Cores 0-1 异步采样零阻塞），并完成 USB 摄像头 /dev/v4l/by-id 永久防漂移寻址",
                "source": "git",
            },
            {
                "id": "git_83016f3",
                "time": "2026-12-10 19:34",
                "ref": "git:83016f3",
                "metric": "双席首帧 69.5 ms · 235 MB",
                "summary": "将双席姿态改为同进程双核连续推理，消除 fork+OpenMP 首次双人 4.1s 死锁并节省 21~102 MB 内存",
                "source": "git",
            },
            {
                "id": "git_7e892a8",
                "time": "2026-12-10 16:54",
                "ref": "git:7e892a8",
                "metric": "快挥急停 2 帧收敛",
                "summary": "补充手腕快挥急停双帧确认吸附、左右腕独立离盘计时与 V4L2 句柄关闭屏障保护",
                "source": "git",
            },
            {
                "id": "git_ffb5b78",
                "time": "2026-12-10 16:07",
                "ref": "git:ffb5b78",
                "metric": "静止跳变 0.0 px (-93%)",
                "summary": "引入 3:4 整数网格死区锁死 ROI 与分级施密特置信度滞回，根除每 10 帧重检周期跳格与遮挡腕飞点",
                "source": "git",
            },
            {
                "id": "git_fb36a06",
                "time": "2026-12-10 15:30",
                "ref": "git:fb36a06",
                "metric": "单人 29.8 FPS · 54°C",
                "summary": "落地 libturbojpeg 解码、ncnn NEON ROI 裁剪、OMP_WAIT_POLICY=PASSIVE 与四核物理分区隔离",
                "source": "git",
            },
            {
                "id": "git_ad753d9",
                "time": "2026-12-09 18:03",
                "ref": "git:ad753d9",
                "metric": "采集滞后 <0.2 ms",
                "summary": "用 Linux 原生 V4L2 ioctl+mmap 双缓冲替代 FFmpeg 管道，消除 33.3 ms 帧尾等待延迟",
                "source": "git",
            },
            {
                "id": "git_8d7846c",
                "time": "2026-12-09 17:12",
                "ref": "git:8d7846c",
                "metric": "四路线热切换 + SSE",
                "summary": "上线 ARMv8.2 FP16 高精/极速与 V3D Vulkan 异构多后端热切换、SSE 实时推送及实测平均帧率统计",
                "source": "git",
            },
            {
                "id": "git_09807e8",
                "time": "2026-12-09 16:00",
                "ref": "git:09807e8",
                "metric": "单人跨中线零重影",
                "summary": "完成跨中线同人碎框合并与上半身解剖几何门控，消除近景单人双框假人与椅背误检",
                "source": "git",
            },
            {
                "id": "init_pi_v4",
                "time": "2026-12-08 18:00",
                "metric": "228 ms · 188 MB",
                "summary": "打通树莓派本机摄像头零重编码实时流与车载硬件遥测初始基线",
                "source": "web",
            },
        ],
        "updated_at": "2026-12-23 12:15",
    },
    {
        "id": "testing",
        "title": "02 · 测试与评价指标",
        "files": "engine/metrics_eval.py · data/eval/ · docs/validation/",
        "readme_url": f"{GITHUB_README_BASE}#module-02",
        "discuss_num": 27,
        "discuss_url": f"{GITHUB_REPO_URL}/issues/27",
        "progress_form_url": GITHUB_PROGRESS_FORM_URL,
        "file_links": [
            {"label": "engine/metrics_eval.py", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/engine/metrics_eval.py"},
            {"label": "data/eval/", "url": f"{GITHUB_REPO_URL}/tree/main/cabin-platform/data/eval"},
            {"label": "docs/validation/", "url": f"{GITHUB_REPO_URL}/tree/main/docs/validation"},
        ],
        "metric_value": "5 段基准 · 12 项指标 · CSV 汇总",
        "walkthrough": "打开「标注与十二项指标」，选择「已标注片段汇总」。若包含上传视频，请分开统计内置五段。",
        "done_items": [
            "五段内置视频共 1,670 帧，支持按席位查看并导出标注汇总。",
            "当前回放投票在 1,682 个有效安全带座位帧上全部判对。样本参与过校准。",
            "3 个抬手事件全部匹配，时间交并比 98.09%。副驾属性缺少真值。",
        ],
        "ref_directions": [
            "核对标注片段数和有效分母",
            "导出混淆矩阵与 CSV",
            "单独记录新增片段表现",
        ],
        "custom_plans": [],
        "updates": [
            {
                "id": "git_ace1683",
                "time": "2026-12-23 12:15",
                "ref": "git:ace1683",
                "metric": "5 段基准 · 12 项指标 · CSV 汇总",
                "summary": "复算回放安全带投票，区分校准样本、上传推理和实时相机。七类视觉复核不计入十二项指标。",
                "source": "git",
            },
            {
                "id": "upd_test_pmic_20261216",
                "time": "2026-12-16 18:20",
                "ref": "pmic-bench",
                "metric": "PMIC 12 轨功耗归档",
                "summary": "补充真实摄像头 MJPEG+SSE 在线推流与单/双席基准流 PMIC 12 轨功耗实验记录，新增 V4L2 节点漂移与功率解析单测",
                "source": "git",
            },
            {
                "id": "git_3b05691",
                "time": "2026-12-10 20:03",
                "ref": "git:3b05691",
                "metric": "10 项 Edge 回归全绿",
                "summary": "新增跨位数耗时/帧率跳变下前端遥测徽标 0.00 px 屏幕坐标锁定无头浏览器回归断言",
                "source": "git",
            },
            {
                "id": "git_7e892a8",
                "time": "2026-12-10 16:54",
                "ref": "git:7e892a8",
                "metric": "34 项 Python 单测通过",
                "summary": "补充 V4L2 mmap 关闭竞态、截断 EXIF 丢弃、双视口左右臂告警高亮与手腕阶跃收敛单测",
                "source": "git",
            },
            {
                "id": "git_ffb5b78",
                "time": "2026-12-10 16:07",
                "ref": "git:ffb5b78",
                "metric": "抗抖与周期防跳单测",
                "summary": "新增 ROI 周期重检零漂移、施密特滞回抗闪烁与 125px 跨体伪峰拦截量化回归用例",
                "source": "git",
            },
            {
                "id": "git_41da261",
                "time": "2026-12-09 17:18",
                "ref": "git:41da261",
                "metric": "CPU vs GPU 评测归档",
                "summary": "归档树莓派 5 四核 Cortex-A76 FP16 与 VideoCore VII Vulkan 精度 (0.45px vs 33.5px) 及帧率实验报告",
                "source": "git",
            },
            {
                "id": "git_53b18bb",
                "time": "2026-12-09 10:30",
                "ref": "git:53b18bb",
                "metric": "测试防冗余规范上线",
                "summary": "建立仓库开发治理与测试归并规范（docs/development.md）及六类评价指标初步构想参考体系",
                "source": "git",
            },
            {
                "id": "init_test_v4",
                "time": "2026-12-08 18:00",
                "metric": "10 项指标自动核算",
                "summary": "上线骨架防抖抑制率、时间交并比 tIoU 与常态误报率 FAR 自动核算基线",
                "source": "web",
            },
        ],
        "updated_at": "2026-12-23 12:15",
    },
    {
        "id": "llm",
        "title": "03 · 大模型问答与复核",
        "files": "engine/llm_copilot.py · engine/driver_vision.py",
        "readme_url": f"{GITHUB_README_BASE}#module-03",
        "discuss_num": 28,
        "discuss_url": f"{GITHUB_REPO_URL}/issues/28",
        "progress_form_url": GITHUB_PROGRESS_FORM_URL,
        "file_links": [
            {"label": "engine/driver_vision.py", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/engine/driver_vision.py"},
            {"label": "engine/llm_copilot.py", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/engine/llm_copilot.py"},
        ],
        "metric_value": "七类主驾行为 · 问答复盘与主动解读",
        "walkthrough": "在组内「举瓶喝水」片段的 3.90 秒处暂停，点「千问智能识别」并选择「仅识别一次」。再问“喝水几次？”，核对证据时刻与来源。",
        "done_items": [
            "本地识别候选动作。经授权后，千问复核两张主驾局部图。",
            "支持手机贴耳、低头看手机、饮水、进食、吸烟、单手托头和单手握盘。",
            "问答可引用复核记录。文字解读优先千问，可切换 CPA 或本地规则，图片仅发千问。",
        ],
        "ref_directions": [
            "确认素材授权与主驾位置",
            "核对调用来源和耗时",
            "关闭大模型验证本地提醒",
        ],
        "custom_plans": [],
        "updates": [
            {
                "id": "git_ace1683",
                "time": "2026-12-23 12:15",
                "ref": "git:ace1683",
                "metric": "七类主驾行为 · 问答复盘与主动解读",
                "summary": "PR #33 合并。视觉复核、主动解读和历史问答已接入，区分模型调用、本地核算和复用记录。",
                "source": "git",
            },
            {
                "id": "git_aa6cdfa",
                "time": "2026-12-09 16:22",
                "ref": "git:aa6cdfa",
                "metric": "跃迁 0ms 触发 + 36 帧节流",
                "summary": "优化实时流主动关怀触发策略：风险状态跃迁即时研判，稳态改为每 36 帧低频保活避免争抢推理算力",
                "source": "git",
            },
            {
                "id": "init_llm_v4",
                "time": "2026-12-08 18:00",
                "metric": "本地兜底 <2 ms",
                "summary": "确立 /api/copilot/analyze 遥测输入契约与分级主动语音播报基线",
                "source": "web",
            },
        ],
        "updated_at": "2026-12-23 12:15",
    },
    {
        "id": "frontend",
        "title": "04 · 前端视觉与交互",
        "files": "web/index.html · web/js/ · web/styles/",
        "readme_url": f"{GITHUB_README_BASE}#module-04",
        "discuss_num": 29,
        "discuss_url": f"{GITHUB_REPO_URL}/issues/29",
        "progress_form_url": GITHUB_PROGRESS_FORM_URL,
        "file_links": [
            {"label": "web/index.html", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/web/index.html"},
            {"label": "web/js/", "url": f"{GITHUB_REPO_URL}/tree/main/cabin-platform/web/js"},
            {"label": "web/styles/", "url": f"{GITHUB_REPO_URL}/tree/main/cabin-platform/web/styles"},
        ],
        "metric_value": "双席数字孪生 · 网页与车载屏",
        "walkthrough": "选择「双人入座与抬手测试」第 266 帧，确认主驾已系带、仅副驾提醒。点击视觉候选只定位，暂停时需手动提交。",
        "done_items": [
            "原片骨架与双席数字孪生同步显示，支持逐帧定位和告警跳转。",
            "网页展示本地感知、视觉复核和模型解读。车载屏支持就地追问与播报。",
            "同页切换视频保留千问智能识别的开关状态，清空上一段结果。倒退时间轴会清除后续高亮。",
        ],
        "ref_directions": [
            "核对左右视口与席位映射",
            "检查切片前后的复核记录",
            "演示前检查车载屏按钮与播报",
        ],
        "custom_plans": [],
        "updates": [
            {
                "id": "git_ace1683",
                "time": "2026-12-23 12:15",
                "ref": "git:ace1683",
                "metric": "双席数字孪生 · 网页与车载屏",
                "summary": "PR #33 合并。网页与车载控制台分开布局，时间轴候选只负责定位，面板按实际请求显示来源和耗时。",
                "source": "git",
            },
            {
                "id": "upd_fe_pmic_20261216",
                "time": "2026-12-16 18:20",
                "ref": "ui-power",
                "metric": "W · FPS/W 实时仪表",
                "summary": "在树莓派 1280×800 车载屏与网页端新增板载功率 (W) 与能效比 (FPS/W) 定宽仪表及顶栏实时功率/温度状态显示",
                "source": "git",
            },
            {
                "id": "git_3b05691",
                "time": "2026-12-10 20:03",
                "ref": "git:3b05691",
                "metric": "定宽槽位 0.00 px 零抖动",
                "summary": "将感知时序定位与硬件遥测数字锁定为等宽右对齐槽位 (.num-slot)，彻底消除耗时位数变化带动后方标签跳动",
                "source": "git",
            },
            {
                "id": "git_ffb5b78",
                "time": "2026-12-10 16:07",
                "ref": "git:ffb5b78",
                "metric": "双视口鼻眼刚体 + 躯干融合",
                "summary": "头环与颈部摆角优先锁定鼻+双眼刚体三角，腰髋与双肩躯干改为连续权重融合并锁稳孪生肩宽基准",
                "source": "git",
            },
            {
                "id": "git_fb36a06",
                "time": "2026-12-10 15:30",
                "ref": "git:fb36a06",
                "metric": "Kiosk 渲染减负 + CPU 绑核",
                "summary": "实时 SSE 高频推帧期间自动挂起后台 20Hz 环境呼吸重绘循环，配合车载屏浏览器 CPU 0-1 亲和隔离",
                "source": "git",
            },
            {
                "id": "git_a738d25",
                "time": "2026-12-10 14:58",
                "ref": "git:a738d25",
                "metric": "实景完整上半身躯干补全",
                "summary": "近景遮挡腰髋时按双肩解剖几何自动补全实景 AR 躯干梯形与脊柱中轴，并拦截车载屏 F1 离线帮助弹窗",
                "source": "git",
            },
            {
                "id": "git_ad753d9",
                "time": "2026-12-09 18:03",
                "ref": "git:ad753d9",
                "metric": "VSync 单槽合帧渲染",
                "summary": "前端 SSE 引入 requestAnimationFrame 单槽最新帧合并与多后端一键切换胶囊，消除画面滞后积压",
                "source": "git",
            },
            {
                "id": "git_ab8b358",
                "time": "2026-12-09 17:44",
                "ref": "git:ab8b358",
                "metric": "单/双手离盘双视口标红",
                "summary": "支持主驾单手与双手同时抬起离盘识别，左右视口对应单臂或双臂同步变红并叠加手腕脉冲告警圈",
                "source": "git",
            },
            {
                "id": "git_80c3eb5",
                "time": "2026-12-09 09:50",
                "ref": "git:80c3eb5",
                "metric": "滑块拼图防扫门禁",
                "summary": "上线公网西电吉祥物缺失块拖动拼图防扫安全验证与合并单元格金色分割线六维指标参考表",
                "source": "git",
            },
            {
                "id": "init_fe_v4",
                "time": "2026-12-08 18:00",
                "metric": "1280×800 零裁切",
                "summary": "完成树莓派车载纯净终端模式与四板块切换极简协作界面",
                "source": "web",
            },
        ],
        "updated_at": "2026-12-23 12:15",
    },
]


def _classify_git_path(rel_path: str) -> Optional[str]:
    p = rel_path.strip().replace("\\", "/").lower()
    if not p:
        return None
    if any(k in p for k in ("local_infer.py", "accel_backends.py", "pi_bridge.py", "pi_push", "relay_local_pi", "greey0417/", "pipeline/", "models/")):
        return "pi_fps"
    if any(k in p for k in ("metrics_eval.py", "data/eval/", "docs/validation/", "docs/development.md", "eval", "test")):
        return "testing"
    if any(k in p for k in ("llm_copilot.py", "driver_vision.py", "copilot", "prompt")):
        return "llm"
    if any(k in p for k in ("web/", ".html", ".css", ".js")):
        return "frontend"
    return None


class TeamProgressHub:
    def __init__(self, data_dir: Path, repo_root: Optional[Path] = None) -> None:
        self.file_path = data_dir / "team_progress.json"
        self.repo_root = repo_root or data_dir.parent
        self._lock = threading.Lock()
        self._git_cache_at = 0.0
        self._git_updates: Dict[str, List[Dict[str, Any]]] = {}
        self._ensure_seeded()

    def _clone_defaults(self) -> List[Dict[str, Any]]:
        return json.loads(json.dumps(DEFAULT_TEAM_GROUPS, ensure_ascii=False))

    def _ensure_seeded(self) -> None:
        if not self.file_path.exists():
            self._write_raw({"schema_version": SCHEMA_VERSION, "groups": self._clone_defaults()})
            return
        try:
            raw = json.loads(self.file_path.read_text("utf-8"))
        except Exception:
            raw = {}
        if raw.get("schema_version") != SCHEMA_VERSION:
            # 升级看板里程碑结构：完整保留组员已填写的 custom_plans 及手动登记的 web_* 更新记录
            old_map = {g.get("id"): g for g in (raw.get("groups") or []) if isinstance(g, dict)}
            upgraded = self._clone_defaults()
            for g in upgraded:
                old = old_map.get(g["id"])
                if old:
                    for key in ("owner", "status"):
                        if old.get(key):
                            g[key] = old[key]
                    if raw.get("schema_version") == 7 and old.get("metric_value") not in (None, V7_METRICS[g["id"]]):
                        g["metric_value"] = old["metric_value"]
                if old and isinstance(old.get("custom_plans"), list):
                    g["custom_plans"] = old["custom_plans"]
                if old and isinstance(old.get("updates"), list):
                    existing_ids = {u.get("id") for u in g["updates"]}
                    for u in old["updates"]:
                        uid = str(u.get("id") or "") if isinstance(u, dict) else ""
                        if (uid.startswith("upd_") or uid.startswith("web_")) and uid not in existing_ids:
                            g["updates"].append(u)
                    g["updates"].sort(key=lambda u: str(u.get("time", "")), reverse=True)
            self._write_raw({"schema_version": SCHEMA_VERSION, "groups": upgraded})

    def _write_raw(self, payload: Dict[str, Any]) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.file_path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, ensure_ascii=False, indent=2)

    def _read_raw(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.file_path.read_text("utf-8"))
            if isinstance(data, dict) and isinstance(data.get("groups"), list):
                return data
        except Exception:
            pass
        return {"schema_version": SCHEMA_VERSION, "groups": self._clone_defaults()}

    def _scan_git_commits(self) -> Dict[str, List[Dict[str, Any]]]:
        """当仓库接入 Git 后，自动解析最近 25 条提交并按修改文件目录归入对应板块（缓存 15 秒避免频繁子进程）。"""
        now = time.time()
        if now - self._git_cache_at < 15.0:
            return self._git_updates
        self._git_cache_at = now
        grouped: Dict[str, List[Dict[str, Any]]] = {g["id"]: [] for g in DEFAULT_TEAM_GROUPS}

        git_dir: Optional[Path] = None
        for cand in (self.repo_root, self.repo_root.parent, self.repo_root.parent / "cabin-detection"):
            if (cand / ".git").exists():
                git_dir = cand
                break
        if git_dir is None:
            self._git_updates = grouped
            return grouped

        try:
            cmd = [
                "git", "-C", str(git_dir), "log", "-n", "25",
                "--date=format:%Y-%m-%d %H:%M",
                "--pretty=format:__COMMIT__|%h|%an|%ad|%s",
                "--name-only",
            ]
            res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3)
            if res.returncode != 0 or not res.stdout:
                self._git_updates = grouped
                return grouped

            cur_commit: Optional[Dict[str, str]] = None
            cur_buckets: set[str] = set()

            def flush_commit() -> None:
                if not cur_commit or not cur_buckets:
                    return
                for b in cur_buckets:
                    if b in grouped and len(grouped[b]) < 6:
                        grouped[b].append({
                            "id": f"git_{cur_commit['hash']}",
                            "time": cur_commit["date"],
                            "author": cur_commit["author"],
                            "ref": f"git:{cur_commit['hash']}",
                            "metric": "",
                            "summary": cur_commit["subject"],
                            "source": "git",
                        })

            for line in res.stdout.splitlines():
                s = line.strip()
                if not s:
                    continue
                if s.startswith("__COMMIT__|"):
                    flush_commit()
                    parts = s.split("|", 4)
                    if len(parts) == 5:
                        cur_commit = {"hash": parts[1], "author": parts[2], "date": parts[3], "subject": parts[4]}
                        cur_buckets = set()
                    else:
                        cur_commit = None
                        cur_buckets = set()
                elif cur_commit is not None:
                    b = _classify_git_path(s)
                    if b:
                        cur_buckets.add(b)
            flush_commit()
        except Exception:
            pass

        self._git_updates = grouped
        return grouped

    def get_board(self, eval_clip_count: int = 0) -> Dict[str, Any]:
        with self._lock:
            data = self._read_raw()
        git_map = self._scan_git_commits()
        default_meta = {d["id"]: d for d in DEFAULT_TEAM_GROUPS}
        groups_out: List[Dict[str, Any]] = []
        for g in data.get("groups", []):
            g_copy = json.loads(json.dumps(g, ensure_ascii=False))
            d_meta = default_meta.get(g_copy.get("id"), {})
            for k in ("title", "walkthrough", "readme_url", "file_links", "discuss_num", "discuss_url", "progress_form_url"):
                if k in d_meta:
                    g_copy[k] = d_meta[k]
            web_updates = g_copy.get("updates") or []
            git_updates = git_map.get(g_copy["id"]) or []
            seen_ids = {u.get("id") for u in web_updates}
            merged = list(web_updates) + [u for u in git_updates if u["id"] not in seen_ids]
            merged.sort(key=lambda u: str(u.get("time", "")), reverse=True)
            g_copy["updates"] = merged[:15]
            groups_out.append(g_copy)

        return {
            "schema_version": SCHEMA_VERSION,
            "groups": groups_out,
            "eval_clip_count": eval_clip_count,
            "defense_date": "2026-12-25",
            "repo_target": "white-0216/cabin-detection",
            "github_url": GITHUB_REPO_URL,
        }

    def update_group(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        统一处理协作看板交互动作：
        - action = 'add_plan': 向本组自主计划栏新增一条计划（支持组员手写或从初步参考方向一键采纳）
        - action = 'toggle_plan': 勾选/取消勾选某条自主计划
        - action = 'delete_plan': 删除某条自主计划
        - action = 'add_update': 追加一条实验结论或阶段进展记录（只追加不覆盖）
        - action = 'update_meta'（或旧版直接传 status/metric_value）: 更新板块顶部状态徽标与核心指标值
        """
        gid = str(payload.get("id", "")).strip()
        action = str(payload.get("action", "update_meta")).strip()
        now_str = time.strftime("%Y-%m-%d %H:%M")

        with self._lock:
            data = self._read_raw()
            groups = data["groups"]
            target = next((g for g in groups if g.get("id") == gid), None)
            if target is None:
                raise ValueError("未知的协作板块编号")

            target.setdefault("custom_plans", [])
            target.setdefault("updates", [])

            if action == "add_plan":
                text = str(payload.get("text", "")).strip()[:140]
                assignee = str(payload.get("assignee", "")).strip()[:24]
                if not text:
                    raise ValueError("计划内容不能为空")
                if not any(p.get("text") == text for p in target["custom_plans"]):
                    target["custom_plans"].append({
                        "id": f"plan_{uuid.uuid4().hex[:8]}",
                        "text": text,
                        "assignee": assignee,
                        "done": False,
                        "created_at": now_str,
                    })
                target["updated_at"] = now_str

            elif action == "toggle_plan":
                pid = str(payload.get("plan_id", "")).strip()
                for p in target["custom_plans"]:
                    if p.get("id") == pid:
                        p["done"] = not bool(p.get("done"))
                        p["updated_at"] = now_str
                        break
                target["updated_at"] = now_str

            elif action == "delete_plan":
                pid = str(payload.get("plan_id", "")).strip()
                target["custom_plans"] = [p for p in target["custom_plans"] if p.get("id") != pid]
                target["updated_at"] = now_str

            elif action == "add_update":
                summary = str(payload.get("summary", "")).strip()[:240]
                author = str(payload.get("author", "")).strip()[:24] or target.get("owner", "组员")
                ref = str(payload.get("ref", "")).strip()[:40]
                metric = str(payload.get("metric", "")).strip()[:36]
                if not summary:
                    raise ValueError("请填写本次更新内容摘要")
                entry = {
                    "id": f"upd_{uuid.uuid4().hex[:8]}",
                    "time": now_str,
                    "author": author,
                    "ref": ref,
                    "metric": metric,
                    "summary": summary,
                    "source": "web",
                }
                target["updates"].insert(0, entry)
                if metric:
                    target["metric_value"] = metric
                if payload.get("status") and str(payload["status"]).strip():
                    target["status"] = str(payload["status"]).strip()[:24]
                target["updated_at"] = now_str

            else:
                if "status" in payload and str(payload["status"]).strip():
                    target["status"] = str(payload["status"]).strip()[:24]
                if "metric_value" in payload and str(payload["metric_value"]).strip():
                    target["metric_value"] = str(payload["metric_value"]).strip()[:36]
                if "owner" in payload and str(payload["owner"]).strip():
                    target["owner"] = str(payload["owner"]).strip()[:24]
                target["updated_at"] = now_str

            self._write_raw({"schema_version": SCHEMA_VERSION, "groups": groups})

        return {"ok": True, **self.get_board()}
