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

SCHEMA_VERSION = 4
GITHUB_REPO_URL = "https://github.com/white-0216/cabin-detection"
GITHUB_README_BASE = f"{GITHUB_REPO_URL}/blob/main/cabin-platform/README.md"

DEFAULT_TEAM_GROUPS: List[Dict[str, Any]] = [
    {
        "id": "pi_fps",
        "title": "01 · 树莓派帧率与功耗",
        "files": "engine/local_infer.py · engine/pi_bridge.py",
        "readme_url": f"{GITHUB_README_BASE}#module-01",
        "file_links": [
            {"label": "engine/local_infer.py", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/engine/local_infer.py"},
            {"label": "engine/pi_bridge.py", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/engine/pi_bridge.py"},
        ],
        "metric_value": "228 ms (~4.4 FPS) · 内存 188 MB",
        "done_items": [
            "树莓派 /dev/video0 硬件流直采已跑通",
            "六模型前排推理与空座门控已上线",
            "片上核心温度与内存实时监测已接入",
        ],
        "ref_directions": [
            "人脸与属性隔帧缓存",
            "姿态模型轻量化提速",
            "实测整机功耗与温升",
        ],
        "custom_plans": [],
        "updates": [
            {
                "id": "init_pi_v4",
                "time": "2026-12-08 18:00",
                "metric": "228 ms · 188 MB",
                "summary": "打通树莓派本机摄像头零重编码实时流与车载硬件遥测基线",
                "source": "web",
            }
        ],
        "updated_at": "2026-12-08 18:00",
    },
    {
        "id": "testing",
        "title": "02 · 测试与评价指标",
        "files": "engine/metrics_eval.py · data/eval/",
        "readme_url": f"{GITHUB_README_BASE}#module-02",
        "file_links": [
            {"label": "engine/metrics_eval.py", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/engine/metrics_eval.py"},
            {"label": "data/eval/", "url": f"{GITHUB_REPO_URL}/tree/main/cabin-platform/data/eval"},
        ],
        "metric_value": "5 段正视基准 · 检出 100% / 误报 0%",
        "done_items": [
            "内置 5 段车内正视基准视频与真值",
            "支持免硬件上传视频与区间打标",
            "10 项核心指标自动核算与表格导出",
        ],
        "ref_directions": [
            "补充夜间与逆光测试集",
            "补充墨镜口罩遮挡样本",
            "输出加速前后精度对比表",
        ],
        "custom_plans": [],
        "updates": [
            {
                "id": "init_test_v4",
                "time": "2026-12-08 18:00",
                "metric": "10 项指标自动核算",
                "summary": "上线骨架防抖抑制率、时间交并比 tIoU 与常态误报率 FAR 自动核算",
                "source": "web",
            }
        ],
        "updated_at": "2026-12-08 18:00",
    },
    {
        "id": "llm",
        "title": "03 · 大模型态势介入",
        "files": "engine/llm_copilot.py",
        "readme_url": f"{GITHUB_README_BASE}#module-03",
        "file_links": [
            {"label": "engine/llm_copilot.py", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/engine/llm_copilot.py"},
        ],
        "metric_value": "本地规则兜底 (<2 ms) · 云端接口就绪",
        "done_items": [
            "前排帧级遥测与告警上下文已打通",
            "断网本地分级语音话术兜底已就绪",
            "预留多模态大模型标准 JSON 挂载口",
        ],
        "ref_directions": [
            "接入云端大模型接口",
            "设计风险跃迁节流触发",
            "评测话术一致性与幻觉率",
        ],
        "custom_plans": [],
        "updates": [
            {
                "id": "init_llm_v4",
                "time": "2026-12-08 18:00",
                "metric": "本地兜底 <2 ms",
                "summary": "确立 /api/copilot/analyze 遥测输入契约与分级主动语音播报基线",
                "source": "web",
            }
        ],
        "updated_at": "2026-12-08 18:00",
    },
    {
        "id": "frontend",
        "title": "04 · 前端视觉与交互",
        "files": "web/index.html · web/js/ · web/styles/",
        "readme_url": f"{GITHUB_README_BASE}#module-04",
        "file_links": [
            {"label": "web/index.html", "url": f"{GITHUB_REPO_URL}/blob/main/cabin-platform/web/index.html"},
            {"label": "web/js/", "url": f"{GITHUB_REPO_URL}/tree/main/cabin-platform/web/js"},
            {"label": "web/styles/", "url": f"{GITHUB_REPO_URL}/tree/main/cabin-platform/web/styles"},
        ],
        "metric_value": "60Hz 双席孪生 · 1280×800 车载屏适配",
        "done_items": [
            "左实景原片与右双席数字孪生同步渲染",
            "骨骼防抖滤波与三态安全带光带已完成",
            "树莓派车载纯净触控屏模式已上线",
        ],
        "ref_directions": [
            "接入浏览器语音合成播报",
            "增加防抖前后对比开关",
            "优化实时模式视觉反馈",
        ],
        "custom_plans": [],
        "updates": [
            {
                "id": "init_fe_v4",
                "time": "2026-12-08 18:00",
                "metric": "1280×800 零裁切",
                "summary": "完成树莓派车载纯净终端模式与分板块极简协作界面",
                "source": "web",
            }
        ],
        "updated_at": "2026-12-08 18:00",
    },
]


def _classify_git_path(rel_path: str) -> Optional[str]:
    p = rel_path.strip().replace("\\", "/").lower()
    if not p:
        return None
    if any(k in p for k in ("local_infer.py", "pi_bridge.py", "pi_push", "relay_local_pi", "greey0417/", "pipeline/", "models/")):
        return "pi_fps"
    if any(k in p for k in ("metrics_eval.py", "data/eval/", "eval", "test")):
        return "testing"
    if any(k in p for k in ("llm_copilot.py", "copilot", "prompt")):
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
            # 升级至极简 v4 结构：保留组员已填写的 custom_plans，重置冗长旧版基线文案
            old_map = {g.get("id"): g for g in (raw.get("groups") or []) if isinstance(g, dict)}
            upgraded = self._clone_defaults()
            for g in upgraded:
                old = old_map.get(g["id"])
                if old and isinstance(old.get("custom_plans"), list):
                    g["custom_plans"] = old["custom_plans"]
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
            if "readme_url" in d_meta:
                g_copy["readme_url"] = d_meta["readme_url"]
            if "file_links" in d_meta:
                g_copy["file_links"] = d_meta["file_links"]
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
