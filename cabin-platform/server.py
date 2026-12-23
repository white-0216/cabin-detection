#!/usr/bin/env python3
"""
智能座舱交互监测平台主服务（server.py）
零第三方 Web 框架依赖，兼容 Python 3.10 ~ 3.14（Windows / macOS / Ubuntu / 树莓派 OS）：
- 公网防扫双步门禁（01 九宫格滑块拼图挑战 -> 02 PBKDF2 口令校验 + __Host-twcabin 主机绑定会话 + 5次爆破熔断 + 严格同源校验）
- 未过门禁前业务 JS / CSS / 视频 / API 全部零指纹隐藏，仅暴露通用访问验证页
- 支持 HTTP Range (206 Partial Content) 逐帧毫秒级拖动回放
- 支持流式二进制视频上传（<=42MB）+ 单任务串行队列保护 + 六模型 ONNX 逐帧推理
- 支持树莓派 5 网线直连（192.168.137.42）实时摄像头抓拍检测与云端心跳桥接
- 支持测试组 30 秒区间真值打标、自动精度/误报/延迟核算与一键 CSV 导出
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import http.cookies
import io
import json
import mimetypes
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
EVAL_DIR = DATA_DIR / "eval"
JOBS_DIR = DATA_DIR / "jobs"

for _d in (UPLOADS_DIR, EVAL_DIR, JOBS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

from engine.accel_backends import pin_current_thread_if_pi5
from engine.contract import ShowcaseRepository
from engine.driver_vision import DriverVision, review_video, video_marks
from engine.llm_copilot import RequestBudget, analyze_cockpit_context, model_config, personal_config
from engine.local_infer import (
    SixModelCabinEngine,
    capture_pi_camera_jpeg,
    grab_local_mjpeg_frame,
    release_local_camera,
)
from engine.metrics_eval import (
    AnnotationConflict, MetricsEvaluator, mirrored_hand_intervals, seed_default_ground_truths, validate_annotation,
)
from engine.pi_bridge import PiDeviceBridge
from engine.team_hub import TeamProgressHub

mimetypes.add_type("font/woff2", ".woff2")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("video/mp4", ".mp4")

# 门禁页所需的通用设计系统公共资源（不含座舱核心业务脚本与视频流）
GATE_PUBLIC_FILES = frozenset({
    "/tanwei.flat.css",
    "/tanwei.fonts.css",
    "/tanwei-prism.js",
    "/cabin-ambient.webp",
})


def resolve_showcase_dir() -> Path:
    local_standalone = DATA_DIR / "showcase"
    if (local_standalone / "pair-frames.json").exists():
        return local_standalone
    sibling = ROOT_DIR.parent / "cabin-test-site" / "public" / "showcase"
    if sibling.exists():
        return sibling
    local_standalone.mkdir(parents=True, exist_ok=True)
    return local_standalone


def resolve_models_dir() -> Path:
    local_standalone = ROOT_DIR / "models"
    if (local_standalone / "FastestDet").exists():
        return local_standalone
    in_repo = ROOT_DIR.parent / "greey0417" / "models"
    if (in_repo / "FastestDet").exists():
        return in_repo
    sibling = ROOT_DIR.parent / "cabin-detection" / "greey0417" / "models"
    if sibling.exists():
        return sibling
    return local_standalone


class CabinAccessGate:
    """
    公网防扫双步准入门禁：
    1. 九宫格滑块拼图挑战（verify，服务端将吉祥物底图划分为九宫格并随机挖出一块生成带凹凸卡扣的滑块与暗色缺口，
       目标坐标仅保留在服务端内存，校验失败立即重随机换位）-> 会话旋转
       -> 口令核验（login，PBKDF2-HMAC-SHA256）-> 会话旋转 -> 准入（ready）
    2. 线上强制使用 __Host-twcabin (HttpOnly; SameSite=Lax; Secure; Path=/)
    3. 内存态会话池容量上限 256，单会话连续错误 5 次立即销毁并触发 429 熔断
    """

    MAX_SESSIONS = 256
    PBKDF2_ITERS = 200_000
    CANVAS_SIZE = 360
    GRID_CELL = 120
    ALIGN_TOLERANCE_PX = 8.0
    _BASE_IMAGE_CACHE: Optional[Image.Image] = None

    @classmethod
    def _load_base_mascot(cls) -> Image.Image:
        if cls._BASE_IMAGE_CACHE is not None:
            return cls._BASE_IMAGE_CACHE
        img_path = WEB_DIR / "xdu-puzzle.webp"
        if img_path.is_file():
            im = Image.open(img_path).convert("RGBA").resize(
                (cls.CANVAS_SIZE, cls.CANVAS_SIZE), Image.Resampling.LANCZOS
            )
        else:
            im = Image.new("RGBA", (cls.CANVAS_SIZE, cls.CANVAS_SIZE), (245, 247, 250, 255))
        cls._BASE_IMAGE_CACHE = im
        return im

    @classmethod
    def _generate_slider_challenge(cls) -> Dict[str, Any]:
        """在 360x360 九宫格吉祥物底图上随机挖出中列或右列的一块（含凹凸拼图卡扣），返回脱敏前端渲染包与服务端秘密目标坐标。"""
        S = 2
        size = cls.CANVAS_SIZE
        cell = cls.GRID_CELL
        pad = 8
        tab_r = 15
        notch_r = 14

        base = cls._load_base_mascot()

        # 叠加清晰的 3x3 九宫格香槟金分割线
        grid_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        gd = ImageDraw.Draw(grid_layer)
        for k in (cell, cell * 2):
            gd.line([(k, 0), (k, size)], fill=(184, 145, 78, 155), width=2)
            gd.line([(0, k), (size, k)], fill=(184, 145, 78, 155), width=2)
        gd.rectangle([0, 0, size - 1, size - 1], outline=(184, 145, 78, 175), width=2)
        scene = Image.alpha_composite(base, grid_layer)

        # 随机选取中列或右列（col in 1, 2）与任意行（row in 0, 1, 2）共 6 个九宫格位，确保水平向右有充足拖动行程
        row = secrets.choice((0, 1, 2))
        col = secrets.choice((1, 2))
        x0, y0 = col * cell, row * cell
        x1, y1 = x0 + cell, y0 + cell

        # 2x 超采样抗锯齿绘制九宫格拼图块轮廓（左侧外凸圆耳 + 底边或顶边内凹圆槽）
        mask_hi = Image.new("L", (size * S, size * S), 0)
        md = ImageDraw.Draw(mask_hi)
        md.rounded_rectangle([x0 * S + 2, y0 * S + 2, x1 * S - 2, y1 * S - 2], radius=9 * S, fill=255)
        rt = tab_r * S
        cx_l, cy_l = x0 * S, (y0 + cell // 2) * S
        md.ellipse([cx_l - rt, cy_l - rt, cx_l + rt, cy_l + rt], fill=255)

        rn = notch_r * S
        notch_y = (y1 * S) if (row < 2 or secrets.randbelow(2) == 0) else (y0 * S)
        cx_b = (x0 + cell // 2) * S
        md.ellipse([cx_b - rn, notch_y - rn, cx_b + rn, notch_y + rn], fill=0)

        mask = mask_hi.resize((size, size), Image.Resampling.LANCZOS)
        dil = mask.filter(ImageFilter.MaxFilter(5))
        ero = mask.filter(ImageFilter.MinFilter(3))
        edge = ImageChops.subtract(dil, ero)

        # 1) 渲染挖出暗色凹槽与描边的九宫格背景图
        bg = scene.copy()
        hole_fill = Image.new("RGBA", (size, size), (10, 16, 28, 186))
        bg = Image.composite(Image.alpha_composite(bg, hole_fill), bg, mask)
        hole_rim = Image.new("RGBA", (size, size), (243, 205, 130, 215))
        bg = Image.composite(Image.alpha_composite(bg, hole_rim), bg, edge)

        # 2) 使用带四周 pad 的扩展画布裁出悬浮拼图块，保证阴影与金边在边缘列也绝不被裁切
        ext_size = size + pad * 2
        ext_base = Image.new("RGBA", (ext_size, ext_size), (0, 0, 0, 0))
        ext_base.paste(base, (pad, pad))
        ext_mask = Image.new("L", (ext_size, ext_size), 0)
        ext_mask.paste(mask, (pad, pad))
        ext_edge = Image.new("L", (ext_size, ext_size), 0)
        ext_edge.paste(edge, (pad, pad))

        cx0 = (x0 - tab_r - 2)
        cy0 = y0
        cx1 = x1 + pad * 2
        cy1 = y1 + pad * 2
        piece_mask = ext_mask.crop((cx0, cy0, cx1, cy1))
        piece_edge = ext_edge.crop((cx0, cy0, cx1, cy1))
        piece_rgb = ext_base.crop((cx0, cy0, cx1, cy1))

        pw, ph = piece_mask.size
        piece_canvas = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        shadow_alpha = piece_mask.filter(ImageFilter.GaussianBlur(3.0))
        shadow_layer = Image.new("RGBA", (pw, ph), (0, 0, 0, 175))
        shadow_layer.putalpha(shadow_alpha)
        piece_canvas.alpha_composite(shadow_layer, (1, 2))

        fg = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        fg.paste(piece_rgb, (0, 0), piece_mask)
        rim_layer = Image.new("RGBA", (pw, ph), (255, 246, 220, 245))
        rim_layer.putalpha(piece_edge)
        fg = Image.alpha_composite(fg, rim_layer)
        piece_canvas = Image.alpha_composite(piece_canvas, fg)

        # 悬浮块完全对齐缺口时在 360x360 坐标系中的精确左上角坐标
        target_left = float(cx0 - pad)
        piece_top = int(cy0 - pad)

        # 随机化滑块起点偏移与右端余量，使每次目标千分比连续变化，杜绝固定比例盲猜
        if col == 1:
            start_left = float(secrets.randbelow(10) - 2)  # -2 .. 7
        else:
            start_left = float(secrets.randbelow(24) + 2)  # 2 .. 25
        right_margin = float(secrets.randbelow(10))        # 0 .. 9
        max_travel = max(80.0, float(size - pw) - right_margin - start_left)
        if target_left > start_left + max_travel:
            max_travel = target_left - start_left + 6.0

        bg_buf = io.BytesIO()
        bg.convert("RGB").save(bg_buf, format="WEBP", quality=88, method=4)
        bg_b64 = base64.b64encode(bg_buf.getvalue()).decode("ascii")

        piece_buf = io.BytesIO()
        piece_canvas.save(piece_buf, format="WEBP", quality=92, method=4)
        piece_b64 = base64.b64encode(piece_buf.getvalue()).decode("ascii")

        return {
            "target_left": target_left,
            "start_left": start_left,
            "max_travel": max_travel,
            "public": {
                "canvas_size": size,
                "bg_url": f"data:image/webp;base64,{bg_b64}",
                "piece_url": f"data:image/webp;base64,{piece_b64}",
                "piece_w": pw,
                "piece_h": ph,
                "piece_top": piece_top,
                "start_left": start_left,
                "max_travel": max_travel,
            },
        }

    @classmethod
    def _verify_slider_payload(cls, challenge: Dict[str, Any], raw_value: str) -> bool:
        """校验前端滑块提交的 'permille:duration_ms:move_count' 载荷是否对齐缺口且具备真实拖动轨迹。"""
        if not challenge or "target_left" not in challenge:
            return False
        parts = raw_value.strip().split(":")
        if len(parts) != 3:
            return False
        try:
            permille = float(parts[0])
            duration_ms = int(parts[1])
            move_count = int(parts[2])
        except ValueError:
            return False
        if not (0.0 <= permille <= 1000.0):
            return False
        if duration_ms < 60 or duration_ms > 120_000 or move_count < 2:
            return False
        actual_left = float(challenge["start_left"]) + (permille / 1000.0) * float(challenge["max_travel"])
        return abs(actual_left - float(challenge["target_left"])) <= cls.ALIGN_TOLERANCE_PX

    def __init__(self, access_code: str, tls_only: bool) -> None:
        self.enabled = bool(access_code)
        self.tls_only = tls_only
        self.cookie_name = "__Host-twcabin" if tls_only else "tw_cabin_local"
        self._salt = secrets.token_bytes(16)
        self._code_hash = (
            hashlib.pbkdf2_hmac("sha256", access_code.encode("utf-8"), self._salt, self.PBKDF2_ITERS)
            if self.enabled
            else b""
        )
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def _check_password(self, candidate: str) -> bool:
        if not self.enabled:
            return True
        cand_hash = hashlib.pbkdf2_hmac("sha256", candidate.encode("utf-8"), self._salt, self.PBKDF2_ITERS)
        return hmac.compare_digest(cand_hash, self._code_hash)

    def _purge_expired(self, now: float) -> None:
        expired = [k for k, v in self._sessions.items() if v["expires"] <= now]
        for k in expired:
            self._sessions.pop(k, None)

    def format_cookie(self, token: str, max_age: int) -> str:
        secure_flag = "; Secure" if self.tls_only else ""
        return f"{self.cookie_name}={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={max_age}{secure_flag}"

    def extract_token(self, cookie_header: str) -> str:
        if not cookie_header:
            return ""
        jar = http.cookies.SimpleCookie()
        try:
            jar.load(cookie_header)
        except Exception:
            return ""
        morsel = jar.get(self.cookie_name)
        return morsel.value if morsel else ""

    def is_ready(self, cookie_header: str) -> bool:
        if not self.enabled:
            return True
        tok = self.extract_token(cookie_header)
        if not tok:
            return False
        now = time.monotonic()
        with self._lock:
            self._purge_expired(now)
            sess = self._sessions.get(tok)
            return bool(sess and sess.get("stage") == "ready")

    def get_or_create_access(self, cookie_header: str) -> Tuple[int, Dict[str, Any], Optional[str]]:
        if not self.enabled:
            return 200, {"stage": "ready"}, None
        tok = self.extract_token(cookie_header)
        now = time.monotonic()
        set_cookie: Optional[str] = None
        with self._lock:
            self._purge_expired(now)
            sess = self._sessions.get(tok)
            if not sess:
                if len(self._sessions) >= self.MAX_SESSIONS:
                    return 429, {}, None
                tok = secrets.token_urlsafe(32)
                sess = {
                    "stage": "verify",
                    "expires": now + 600.0,
                    "slider": self._generate_slider_challenge(),
                    "tries": 0,
                }
                self._sessions[tok] = sess
                set_cookie = self.format_cookie(tok, 600)
            payload: Dict[str, Any] = {"stage": sess["stage"]}
            if sess["stage"] == "verify":
                slider_info = sess.get("slider") or self._generate_slider_challenge()
                sess["slider"] = slider_info
                payload["slider"] = dict(slider_info["public"])
            return 200, payload, set_cookie

    def step_transition(self, path: str, cookie_header: str, value: str) -> Tuple[int, Dict[str, Any], Optional[str]]:
        tok = self.extract_token(cookie_header)
        now = time.monotonic()
        with self._lock:
            self._purge_expired(now)
            if path == "/api/logout":
                self._sessions.pop(tok, None)
                return 200, {}, self.format_cookie("", 0)

            expected_stage = "verify" if path == "/api/verify" else "login"
            sess = self._sessions.get(tok)
            if not sess or sess.get("stage") != expected_stage:
                return 401, {}, None

            if expected_stage == "verify":
                valid = self._verify_slider_payload(sess.get("slider", {}), value)
            else:
                valid = self._check_password(value.strip())

            if not valid:
                sess["tries"] += 1
                if sess["tries"] >= 5:
                    self._sessions.pop(tok, None)
                    return 429, {}, self.format_cookie("", 0)
                if expected_stage == "verify":
                    # 单次未对齐立即换用新的九宫格随机缺口，防止固定位置枚举试探
                    sess["slider"] = self._generate_slider_challenge()
                    return 403, {"slider": dict(sess["slider"]["public"])}, None
                return 403, {}, None

            # 验证通过后立即销毁旧令牌并旋转新令牌（防会话固定）
            self._sessions.pop(tok, None)
            new_tok = secrets.token_urlsafe(32)
            next_stage, ttl = ("login", 600) if expected_stage == "verify" else ("ready", 14400)
            self._sessions[new_tok] = {
                "stage": next_stage,
                "expires": now + ttl,
                "tries": 0,
            }
            return 200, {"stage": next_stage}, self.format_cookie(new_tok, ttl)


class InferenceJobQueue:
    """单并发串行推理任务队列，防止多队员同时上传撑爆 2GB 云服务器内存。"""

    def __init__(self, engine: SixModelCabinEngine, uploads_dir: Path, repo: ShowcaseRepository) -> None:
        self.engine = engine
        self.uploads_dir = uploads_dir
        self.repo = repo
        self._lock = threading.Lock()
        self._infer_sem = threading.Semaphore(1)
        self.jobs: Dict[str, Dict[str, Any]] = {}

    def submit(self, video_path: Path, clip_id: str, title: str, flip_seats: bool, sample_fps: float) -> Dict[str, Any]:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        job = {
            "job_id": job_id,
            "clip_id": clip_id,
            "title": title,
            "status": "queued",
            "done_frames": 0,
            "total_frames": 1,
            "message": "已进入串行推理队列，等待引擎调度…",
            "error": None,
            "created_at": time.time(),
        }
        with self._lock:
            self.jobs[job_id] = job

        t = threading.Thread(
            target=self._worker,
            args=(job_id, video_path, clip_id, title, flip_seats, sample_fps),
            daemon=True,
        )
        t.start()
        return job

    def _worker(
        self,
        job_id: str,
        video_path: Path,
        clip_id: str,
        title: str,
        flip_seats: bool,
        sample_fps: float,
    ) -> None:
        with self._infer_sem:
            self._update(job_id, status="running", message="正在加载六模型 ONNX 推理会话…")
            try:
                def on_prog(done: int, total: int, msg: str) -> None:
                    self._update(job_id, done_frames=done, total_frames=total, message=msg)

                result = self.engine.infer_video_file(
                    video_path=video_path,
                    clip_id=clip_id,
                    title=title,
                    flip_seats=flip_seats,
                    sample_fps=sample_fps,
                    on_progress=on_prog,
                )
                out_json = self.uploads_dir / f"{clip_id}.json"
                with open(out_json, "w", encoding="utf-8") as fp:
                    json.dump(result, fp, ensure_ascii=False, separators=(",", ":"))
                # 将大体积上传原片自动转码为 faststart 秒开流式 MP4，保障公网流畅回放
                try:
                    if video_path.is_file() and video_path.stat().st_size > 1_200_000:
                        self._update(job_id, message="正在封装流式秒开视频索引 (faststart)…")
                        tmp_mp4 = video_path.with_suffix(".fast.mp4")
                        ff_cmd = [
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                            "-i", str(video_path),
                            "-vf", "scale='min(960,iw)':-2",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                            "-pix_fmt", "yuv420p", "-g", "30",
                            "-movflags", "+faststart", "-an",
                            str(tmp_mp4),
                        ]
                        if subprocess.run(ff_cmd, timeout=90).returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 8192:
                            tmp_mp4.replace(video_path)
                        elif tmp_mp4.exists():
                            tmp_mp4.unlink(missing_ok=True)
                except Exception:
                    pass
                self._update(
                    job_id,
                    status="completed",
                    done_frames=result["frame_count"],
                    total_frames=max(1, result["frame_count"]),
                    message=f"逐帧推理完成（共 {result['frame_count']} 帧）",
                )
            except Exception as exc:
                self._update(job_id, status="failed", error=str(exc), message=f"推理失败: {exc}")

    def _update(self, job_id: str, **kwargs: Any) -> None:
        with self._lock:
            if job_id in self.jobs:
                self.jobs[job_id].update(kwargs)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self.jobs.get(job_id)
            return dict(j) if j else None


class DeviceBusyError(RuntimeError):
    """当树莓派摄像头正在被另一页面或上一未决请求占用抓拍时抛出，避免跨页面积压请求。"""


class CopilotSessions:
    """Short-lived, tab-specific capabilities bound to the current access session."""
    TTL = 900

    def __init__(self):
        self.lock = threading.Lock()
        self.entries = {}

    def discard(self, token, owner):
        with self.lock:
            entry = self.entries.get(token)
            if entry and entry[0] == owner:
                self.entries.pop(token)[3].cancel()

    def clear_owner(self, owner):
        with self.lock:
            for token, entry in list(self.entries.items()):
                if entry[0] == owner:
                    self.entries.pop(token)[3].cancel()

    def issue(self, owner, config):
        with self.lock:
            if len(self.entries) >= 32:
                return None
            token = secrets.token_urlsafe(32)
            timer = threading.Timer(self.TTL, self.discard, args=(token, owner))
            timer.daemon = True
            self.entries[token] = (owner, config, time.monotonic() + self.TTL, timer)
            timer.start()
            return token

    def lookup(self, token, owner):
        with self.lock:
            entry = self.entries.get(token)
            if entry and entry[0] == owner and time.monotonic() < entry[2]:
                return entry[1]
        return None


class AppContext:
    LIVE_OWNER_LEASE_SEC = 10.0

    def __init__(
        self,
        access_code: str,
        allowed_host: str,
        device_token: str,
        pi_ssh_key: Optional[str],
        local_open: bool = False,
        car_screen: bool = False,
        data_dir: Optional[Path] = None,
    ) -> None:
        base_data = Path(data_dir).resolve() if data_dir is not None else DATA_DIR
        self.data_dir = base_data
        self.uploads_dir = base_data / "uploads"
        self.eval_dir = base_data / "eval"
        self.jobs_dir = base_data / "jobs"
        for _d in (self.uploads_dir, self.eval_dir, self.jobs_dir):
            _d.mkdir(parents=True, exist_ok=True)

        self.showcase_dir = resolve_showcase_dir()
        self.models_dir = resolve_models_dir()
        seed_default_ground_truths(self.eval_dir)
        self.repo = ShowcaseRepository(self.showcase_dir, self.uploads_dir)
        self.engine = SixModelCabinEngine(self.models_dir)
        self.evaluator = MetricsEvaluator(self.eval_dir)
        self.copilot_budget = RequestBudget(self.data_dir)
        self.vision = DriverVision(self.copilot_budget)
        self.copilot_sessions = CopilotSessions()
        self.allowed_host = allowed_host.strip()
        self.car_screen = bool(car_screen and not self.allowed_host)
        # 仅当本机/树莓派车载屏显式传入 --local-open 或 --car-screen 且未绑定公网域名时开启免密直开
        eff_code = "" if ((local_open or self.car_screen) and not self.allowed_host) else access_code.strip()
        self.gate = CabinAccessGate(eff_code, tls_only=bool(self.allowed_host))
        # 云端公网环境跳过 192.168.137.42 局域网 TCP 探活，彻底消除 600ms 超时阻塞；仅接受树莓派反向心跳推送
        self.pi_bridge = PiDeviceBridge(
            "192.168.137.42",
            22,
            enable_lan_probe=not bool(self.allowed_host),
            terminal_mode="car_screen" if self.car_screen else "web_full",
            pi_ssh_key=pi_ssh_key,
        )
        self.team_hub = TeamProgressHub(self.data_dir, ROOT_DIR)
        self.job_queue = InferenceJobQueue(self.engine, self.uploads_dir, self.repo)
        self.device_token = device_token.strip() or secrets.token_urlsafe(24)
        self._live_lock = threading.Lock()
        self._live_meta_lock = threading.Lock()
        self._live_owner_id: Optional[str] = None
        self._live_owner_seen: float = 0.0
        self._live_capturing: bool = False
        self._live_capture_gen: int = 0

    def is_capture_enabled(self) -> bool:
        if self.allowed_host:
            return False
        return bool(self.pi_bridge.is_capture_enabled())

    def video_vision_enabled(self) -> bool:
        web = self.allowed_host and self.gate.enabled and os.getenv("CABIN_VIDEO_VISION") == "1"
        kiosk = self.car_screen and not self.allowed_host and os.getenv("CABIN_PI_VISION") == "1"
        if not (web or kiosk):
            return False
        config = model_config()
        return bool(config and config.provider == "qwen")

    def vision_available(self) -> bool:
        if not self.car_screen or self.allowed_host or os.getenv("CABIN_PI_VISION") != "1":
            return False
        config = model_config()
        return bool(config and config.provider == "qwen" and self.pi_bridge.has_local_v4l2_camera())

    def get_device_status(self) -> Dict[str, Any]:
        status = self.pi_bridge.get_status()
        if self.allowed_host:
            status["capture_enabled"] = False
            status["mjpeg_stream"] = False
            status["sse_stream"] = False
        else:
            status["sse_stream"] = bool(
                status.get("capture_enabled")
                and status.get("mjpeg_stream")
                and self.pi_bridge.has_local_v4l2_camera()
            )
        status["vision_available"] = self.vision_available()
        status["active_backend"] = self.engine.accel.active_id
        status["backend_label"] = self.engine.accel.active_spec()["label"]
        status["backends"] = self.engine.accel.list_profiles()
        return status

    def set_pi_infer_backend(self, profile_id: str, client_id: str = "") -> Dict[str, Any]:
        norm_cid = (client_id or "").strip()[:64]
        now = time.monotonic()
        with self._live_meta_lock:
            lease_active = self._live_owner_id is not None and (now - self._live_owner_seen) < self.LIVE_OWNER_LEASE_SEC
            if lease_active and norm_cid and self._live_owner_id != norm_cid:
                raise DeviceBusyError("树莓派摄像头正在被另一会话占用中，无法切换推理后端")
            if lease_active and not norm_cid:
                raise DeviceBusyError("树莓派摄像头采集中，请传入当前会话标识切换后端")
        with self._live_lock:
            return self.engine.set_backend(profile_id)

    def can_open_live_stream(self, client_id: str) -> bool:
        """校验给定客户端是否持有或可合法取得当前实时摄像头租约（不抢占其他活跃会话）。"""
        norm_cid = (client_id or "").strip()[:64]
        if not norm_cid:
            return False
        now = time.monotonic()
        with self._live_meta_lock:
            lease_active = self._live_owner_id is not None and (now - self._live_owner_seen) < self.LIVE_OWNER_LEASE_SEC
            if lease_active and self._live_owner_id != norm_cid:
                return False
            if self._live_owner_id is None or not lease_active:
                self.vision.close()
                self._live_owner_id = norm_cid
            self._live_owner_seen = now
            return True

    def is_live_stream_owner_active(self, client_id: str) -> bool:
        norm_cid = (client_id or "").strip()[:64]
        with self._live_meta_lock:
            if self._live_owner_id != norm_cid:
                return False
            return (time.monotonic() - self._live_owner_seen) < self.LIVE_OWNER_LEASE_SEC

    def capture_pi_live_frame(
        self,
        flip_seats: bool = False,
        client_id: str = "",
        omit_image: bool = False,
    ) -> Dict[str, Any]:
        if not self._live_lock.acquire(blocking=False):
            raise DeviceBusyError("树莓派摄像头正在采集中，请稍后重试")
        norm_cid = (client_id or "").strip()[:64]
        now = time.monotonic()
        with self._live_meta_lock:
            lease_active = self._live_owner_id is not None and (now - self._live_owner_seen) < self.LIVE_OWNER_LEASE_SEC
            # 租期内拒绝其他页面在两帧空隙间抢占摄像头归属，仅允许当前归属方续帧
            if lease_active and self._live_owner_id != norm_cid:
                self._live_lock.release()
                raise DeviceBusyError("树莓派摄像头正在被另一会话占用中，请稍后重试")
            expired = self._live_owner_id is not None and not lease_active
            self._live_capturing = True
            self._live_owner_id = norm_cid
            self._live_owner_seen = now
            self._live_capture_gen += 1
        try:
            if expired:
                self.vision.close()
                self.engine.reset_live_state()
            last_exc: Optional[Exception] = None
            for attempt in range(2):
                try:
                    raw_jpg, source_desc = capture_pi_camera_jpeg(self.pi_bridge)
                    opts = {"omit_image": True} if omit_image else {}
                    payload = self.engine.infer_single_jpeg(raw_jpg, source_desc, flip_seats=flip_seats, **opts)
                    try:
                        review = self.vision.feed(norm_cid, flip_seats, payload, raw_jpg)
                        if review is not None:
                            payload["vision"] = review
                    except Exception:
                        # Optional review must never trigger another capture/inference.
                        self.vision.close()
                    return payload
                except Exception as exc:
                    last_exc = exc
                    if attempt == 0:
                        time.sleep(0.035)
                        continue
                    raise
            assert last_exc is not None
            raise last_exc
        finally:
            with self._live_meta_lock:
                self._live_capturing = False
                if self._live_owner_id == norm_cid:
                    self._live_owner_seen = time.monotonic()
            self._live_lock.release()

    def release_pi_camera(self, client_id: str = "") -> Dict[str, Any]:
        norm_cid = (client_id or "").strip()[:64]
        req_at = time.monotonic()
        with self._live_meta_lock:
            owner = self._live_owner_id
            capturing = self._live_capturing
            lease_active = (req_at - self._live_owner_seen) < self.LIVE_OWNER_LEASE_SEC
            # 非当前采集归属方（或未提供身份标识且另一会话正忙/仍在租期内）绝不阻塞也不重置摄像头与帧号
            if not norm_cid and capturing:
                return {"ok": True, "released": False, "busy": True}
            if owner is not None and owner != norm_cid and (capturing or lease_active):
                return {"ok": True, "released": False, "reason": "held_by_other"}
            if owner is None and capturing:
                return {"ok": True, "released": False, "busy": True}
            # 采样当前采集代次：仅用来识别在 pause/release 之后才发起的“新”抓拍，当前在途帧正常完成不视作被抢占
            req_gen = self._live_capture_gen

        if norm_cid:
            # 确认归属权为当前页面自身：等待本页面在途帧结束后有序释放
            self._live_lock.acquire()
        elif not self._live_lock.acquire(blocking=False):
            return {"ok": True, "released": False, "busy": True}

        try:
            with self._live_meta_lock:
                # 二次核验：仅当等待锁期间真的发起了新一轮抓拍（capture_gen 推进）或归属易主时才放弃释放
                if self._live_capture_gen != req_gen:
                    return {"ok": True, "released": False, "reason": "superseded"}
                if self._live_owner_id is not None and self._live_owner_id != norm_cid and (time.monotonic() - self._live_owner_seen) < self.LIVE_OWNER_LEASE_SEC:
                    return {"ok": True, "released": False, "reason": "held_by_other"}
                self.vision.close()
                self._live_owner_id = None
                self._live_owner_seen = 0.0
            release_local_camera(self.engine)
            return {"ok": True, "released": True}
        finally:
            self._live_lock.release()


CTX: Optional[AppContext] = None
RANGE_RE = re.compile(r"bytes=(\d+)-(\d*)")


class CabinHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[cabin] {self.address_string()} - {fmt % args}\n")

    def _init_evaluator_compat(self) -> None:
        pass

    def _validate_host_and_origin(self, require_origin: bool = False) -> bool:
        assert CTX is not None
        # 当未开启门禁（本机 --local-open 或树莓派 --car-screen）且监听全网卡时，仅放行本机回环与电脑网线直连网段 (192.168.137.0/24)，拒绝热点/外部网段未授权访问
        if not CTX.gate.enabled and not CTX.allowed_host:
            client_ip = self.client_address[0]
            if client_ip != "127.0.0.1" and not client_ip.startswith("192.168.137."):
                return False
        host = self.headers.get("Host", "").strip()
        if CTX.allowed_host:
            proto = self.headers.get("X-Forwarded-Proto", "").strip()
            if host != CTX.allowed_host or proto != "https":
                return False
            if require_origin:
                origin = self.headers.get("Origin", "").strip()
                if origin != f"https://{CTX.allowed_host}":
                    return False
        elif require_origin:
            origin = self.headers.get("Origin", "").strip()
            if origin and origin not in (f"http://{host}", f"https://{host}"):
                return False
        return True

    def _kiosk_request(self) -> bool:
        host = self.headers.get("Host", "")
        port = self.server.server_port
        return (self.client_address[0] == "127.0.0.1" and self.headers.get("X-Forwarded-For") is None
                and host in (f"127.0.0.1:{port}", f"localhost:{port}")
                and (self.command == "GET" or self.headers.get("Origin") == "http://" + host))

    def _video_allowed(self) -> bool:
        return CTX.video_vision_enabled() and (not CTX.car_screen or self._kiosk_request())

    def _ensure_post_stream_clean(self) -> None:
        if getattr(self, "command", "") != "POST" or getattr(self, "_post_stream_clean", False):
            return
        self._post_stream_clean = True
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            self.close_connection = True
            return
        if length <= 0:
            return
        if length <= 8192:
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(remaining)
                if not chunk:
                    self.close_connection = True
                    break
                remaining -= len(chunk)
        else:
            # 未消费的大请求体（如 401/403/413 拒绝上传）直接断开持久连接，防止 HTTP/1.1 粘包错位
            self.close_connection = True

    def _send_empty(self, status: int) -> None:
        self._ensure_post_stream_clean()
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "private, no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()

    def _send_json(self, data: Any, status: int = 200, extra_headers: Optional[Dict[str, str]] = None) -> None:
        self._ensure_post_stream_clean()
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if extra_headers and "Cache-Control" in extra_headers:
            pass
        else:
            self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200, extra_headers: Optional[Dict[str, str]] = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _serve_file_with_range(self, path: Path, cache_header: str = "private, no-store") -> None:
        if not path.is_file():
            self._send_json({}, 404)
            return
        ctype, _ = mimetypes.guess_type(str(path))
        ctype = ctype or "application/octet-stream"
        file_size = path.stat().st_size
        range_hdr = self.headers.get("Range")

        if range_hdr and ctype.startswith("video/"):
            m = RANGE_RE.match(range_hdr.strip())
            if m:
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else file_size - 1
                end = min(end, file_size - 1)
                if start >= file_size or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", cache_header)
                self.end_headers()
                if self.command == "HEAD":
                    return
                with open(path, "rb") as fp:
                    fp.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fp.read(min(65536, remaining))
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            break
                        remaining -= len(chunk)
                return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(file_size))
        if ctype.startswith("video/"):
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", cache_header)
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as fp:
            while True:
                chunk = fp.read(65536)
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break

    def _read_json_body(self, max_bytes: int = 2 * 1024 * 1024) -> Optional[Dict[str, Any]]:
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            return None
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None
        if length <= 0 or length > max_bytes:
            return None
        try:
            raw = self.rfile.read(length)
            if len(raw) == length:
                self._post_stream_clean = True
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            self.close_connection = True
            return None

    def do_HEAD(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path.startswith("/api/"):
            self._send_empty(405)
            return
        self.do_GET()

    def do_GET(self) -> None:
        assert CTX is not None
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        # 仅限本机回环 (127.0.0.1) 的内部探活接口，公网 Nginx 层已拦截为 404
        if path == "/api/health" and self.client_address[0] == "127.0.0.1" and not self.headers.get("X-Forwarded-For"):
            self._send_json({"ok": True, "models": CTX.engine.available_models()})
            return

        if not self._validate_host_and_origin(require_origin=False):
            self._send_empty(400)
            return

        # 1. 门禁页所需的通用基础样式与字体（不泄露任何座舱业务信息）
        if path in GATE_PUBLIC_FILES or path.startswith("/fonts/"):
            target = (WEB_DIR / path.lstrip("/")).resolve()
            if str(target).startswith(str(WEB_DIR.resolve())) and target.is_file():
                cache = "public, max-age=604800, immutable" if path.startswith("/fonts/") else "public, max-age=3600"
                self._serve_file_with_range(target, cache)
                return
            self._send_json({}, 404)
            return

        cookie_hdr = self.headers.get("Cookie", "")

        # 2. 双步门禁状态获取接口
        if path == "/api/access":
            if parsed.query:
                self._send_json({}, 400)
                return
            status, payload, set_cookie = CTX.gate.get_or_create_access(cookie_hdr)
            headers = {"Set-Cookie": set_cookie} if set_cookie else None
            self._send_json(payload, status, headers)
            return

        # 3. 未通过双步验证前：首页直接返回通用脱敏访问验证页，其余所有业务路径一律返回空 401
        if not CTX.gate.is_ready(cookie_hdr):
            if path == "/":
                self._serve_file_with_range(WEB_DIR / "access.html", "private, no-store")
            else:
                self._send_json({}, 401)
            return

        # --- 以下所有资源与接口仅对通过双步验证的受信任会话开放 ---
        if path == "/":
            self._serve_file_with_range(WEB_DIR / "index.html", "private, no-store")
            return

        if path == "/styles/cockpit.css" or path in ("/js/stage.js", "/js/twin.js", "/js/app.js"):
            target = (WEB_DIR / path.lstrip("/")).resolve()
            if str(target).startswith(str(WEB_DIR.resolve())) and target.is_file():
                self._serve_file_with_range(target, "private, max-age=300")
                return
            self._send_json({}, 404)
            return

        if path == "/api/team/board":
            self._send_json(CTX.team_hub.get_board(len(CTX.repo.list_clips())))
            return

        if path.startswith("/media/showcase/") or path.startswith("/media/uploads/"):
            parts = path.strip("/").split("/", 2)
            if len(parts) == 3:
                fname = urllib.parse.unquote(parts[2])
                media_file = CTX.repo.resolve_media_file(parts[1], fname)
                if media_file:
                    # 线上 Nginx 环境走 X-Accel-Redirect 内核 sendfile 零拷贝直出，完美支持高并发分片与本地强缓存
                    if self.headers.get("X-Use-Accel") == "1":
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "video/mp4")
                        self.send_header("Cache-Control", "private, max-age=86400")
                        self.send_header("X-Accel-Redirect", f"/_internal_media/{parts[1]}/{media_file.name}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    self._serve_file_with_range(media_file, "private, max-age=86400")
                    return
            self._send_json({}, 404)
            return

        if path == "/api/clips":
            self._send_json({
                "clips": CTX.repo.list_clips(),
                "terminal_mode": "car_screen" if CTX.car_screen else "web_full",
                "capture_enabled": CTX.is_capture_enabled(),
            })
            return

        if path.startswith("/api/clips/"):
            clip_id = urllib.parse.unquote(path[len("/api/clips/"):])
            payload = CTX.repo.get_clip_payload(clip_id)
            if not payload:
                self._send_json({}, 404)
                return
            extra = {}
            if self._video_allowed():
                extra["vision_marks"] = [video_marks(payload["frames"], flip) for flip in (False, True)]
            self._send_json(
                {**payload, **extra, "mirrored_hand_intervals": mirrored_hand_intervals(payload)},
                200, {"Cache-Control": "private, max-age=600"},
            )
            return

        if path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/"):]
            job = CTX.job_queue.get(job_id)
            if not job:
                self._send_json({}, 404)
                return
            self._send_json(job)
            return

        if path == "/api/device/status":
            self._send_json(CTX.get_device_status())
            return

        if path == "/api/device/stream.mjpg":
            if not CTX.is_capture_enabled() or not CTX.pi_bridge.has_local_v4l2_camera():
                self._send_json({"ok": False, "capture_disabled": True}, 403)
                return
            qs_get = urllib.parse.parse_qs(parsed.query)
            cid = (qs_get.get("client_id", [""])[0] or "").strip()[:64]
            if not CTX.can_open_live_stream(cid):
                self._send_json({"ok": False, "busy": True, "error": "摄像头正在被另一会话占用中"}, 409)
                return
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=cabinframe")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command == "HEAD":
                return
            pin_current_thread_if_pi5({0, 1})
            last_seq = -1
            try:
                # 先发首边界，随后每帧尾部紧跟下一边界单包合并冲刷，使 Chromium 无需等下一帧到达即可立即解码渲染当前帧
                self.wfile.write(b"--cabinframe\r\n")
                self.wfile.flush()
                while CTX.is_live_stream_owner_active(cid):
                    jpg, seq = grab_local_mjpeg_frame(last_seen_seq=last_seq, wait_sec=0.35)
                    if not CTX.is_live_stream_owner_active(cid):
                        break
                    if not jpg or seq == last_seq:
                        continue
                    last_seq = seq
                    frame_pkt = (
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                        + jpg
                        + b"\r\n--cabinframe\r\n"
                    )
                    self.wfile.write(frame_pkt)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        if path == "/api/device/events":
            if not CTX.is_capture_enabled() or not CTX.pi_bridge.has_local_v4l2_camera():
                self._send_json({"ok": False, "capture_disabled": True}, 403)
                return
            qs_ev = urllib.parse.parse_qs(parsed.query)
            cid = (qs_ev.get("client_id", [""])[0] or "").strip()[:64]
            flip_ev = (qs_ev.get("flip", ["0"])[0] or "0") in ("1", "true", "yes")
            if not CTX.can_open_live_stream(cid):
                self._send_json({"ok": False, "busy": True, "error": "摄像头正在被另一会话占用中"}, 409)
                return
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command == "HEAD":
                return
            try:
                while CTX.is_live_stream_owner_active(cid):
                    try:
                        payload = CTX.capture_pi_live_frame(
                            flip_seats=flip_ev,
                            client_id=cid,
                            omit_image=True,
                        )
                    except DeviceBusyError:
                        time.sleep(0.025)
                        continue
                    except Exception as exc:
                        err_pkt = json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, separators=(",", ":"))
                        self.wfile.write(f"data: {err_pkt}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.25)
                        continue
                    if not CTX.is_live_stream_owner_active(cid):
                        break
                    msg = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                    self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        if path.startswith("/api/eval/clip/"):
            clip_id = urllib.parse.unquote(path[len("/api/eval/clip/"):])
            payload = CTX.repo.get_clip_payload(clip_id)
            if not payload:
                self._send_json({}, 404)
                return
            self._send_json(CTX.evaluator.evaluate_clip(payload))
            return

        if path == "/api/eval/summary":
            self._send_json(CTX.evaluator.evaluate_summary(CTX.repo))
            return

        if path == "/api/eval/export.csv":
            csv_text = CTX.evaluator.export_summary_csv(CTX.repo)
            self._send_bytes(
                csv_text.encode("utf-8"),
                "text/csv; charset=utf-8",
                200,
                {"Content-Disposition": 'attachment; filename="cabin_metrics_summary.csv"'},
            )
            return

        self._send_json({}, 404)

    def do_POST(self) -> None:
        assert CTX is not None
        self._post_stream_clean = False
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        # 树莓派设备反向心跳接口（使用独立设备令牌常量时间鉴权，不依赖浏览器 Origin）
        if path == "/api/device/push":
            if not self._validate_host_and_origin(require_origin=False):
                self._send_empty(400)
                return
            dev_tok = self.headers.get("X-Device-Token", "").strip()
            if not hmac.compare_digest(dev_tok, CTX.device_token):
                self._send_json({}, 403)
                return
            body = self._read_json_body(4 * 1024 * 1024)
            if body is None:
                self._send_json({}, 400)
                return
            self._send_json(CTX.pi_bridge.ingest_push(body))
            return

        # 所有浏览器 POST 请求强制校验 Host、HTTPS 与同源 Origin
        if not self._validate_host_and_origin(require_origin=True):
            self._send_json({}, 403)
            return

        cookie_hdr = self.headers.get("Cookie", "")

        # 1. 双步门禁验证与登出接口
        if path in ("/api/verify", "/api/login", "/api/logout"):
            if path == "/api/logout":
                if CTX.gate.enabled:
                    CTX.copilot_sessions.clear_owner(CTX.gate.extract_token(cookie_hdr))
                status, payload, set_cookie = CTX.gate.step_transition(path, cookie_hdr, "")
                headers = {"Set-Cookie": set_cookie} if set_cookie else None
                self._send_json(payload, status, headers)
                return
            body = self._read_json_body(512)
            if body is None or not isinstance(body.get("value"), str):
                self._send_json({}, 400)
                return
            status, payload, set_cookie = CTX.gate.step_transition(path, cookie_hdr, body["value"])
            headers = {"Set-Cookie": set_cookie} if set_cookie else None
            self._send_json(payload, status, headers)
            return

        # 2. 业务写入与推理接口必须已处于 ready 准入态
        if not CTX.gate.is_ready(cookie_hdr):
            self._send_json({}, 401)
            return

        if path == "/api/video/vision":
            if not self._video_allowed() or self.headers.get("X-Cabin-Session"):
                self._send_json({"error": "当前环境未启用共享千问视觉复核"}, 403)
                return
            body = self._read_json_body(2048) or {}
            cid, clip_id = body.get("client_id"), body.get("clip_id")
            flip, index = body.get("flip"), body.get("index")
            if (body.get("consent") is not True or type(flip) is not bool or type(index) is not int
                    or not isinstance(cid, str) or not 1 <= len(cid) <= 64
                    or not isinstance(clip_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", clip_id)):
                self._send_json({"error": "请确认片段、席位及图片授权"}, 400)
                return
            from engine import llm_copilot
            if not llm_copilot.SLOTS.acquire(blocking=False):
                self._send_json({"error": "模型正忙，请稍后重试"}, 409)
                return
            try:
                clip = CTX.repo.get_clip_payload(clip_id)
                if not clip or clip["id"] != clip_id or not 0 <= index < len(clip["frames"]):
                    self._send_json({"error": "找不到对应的视频帧"}, 404)
                    return
                result = review_video(CTX.repo, clip, index, flip, CTX.copilot_budget, model_config())
                session = CTX.gate.extract_token(cookie_hdr) if CTX.gate.enabled else "local"
                owner = (session, cid, clip_id, flip)
                CTX.vision.remember(owner, result)
            except urllib.error.HTTPError as exc:
                exc.close()
                self._send_json({"error": f"千问视觉请求失败（HTTP {exc.code}）"}, 502)
                return
            except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.SubprocessError):
                self._send_json({"error": "视频取帧或千问复核未完成，请稍后重试"}, 502)
                return
            finally:
                llm_copilot.SLOTS.release()
            self._send_json(result, 200, {"Cache-Control": "no-store"})
            return

        if path == "/api/upload":
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json({"error": "无效的上传长度请求头"}, 400)
                return
            max_upload = 42 * 1024 * 1024
            if length <= 0 or length > max_upload:
                self._send_json({"error": "请上传 40 MB 以内的 MP4 视频文件"}, 413)
                return

            orig_name = (qs.get("filename", ["test.mp4"])[0] or "test.mp4").strip()
            title = (qs.get("title", [""])[0] or Path(orig_name).stem)[:48].strip() or "上传测试视频"
            flip_seats = qs.get("flip", ["0"])[0] in ("1", "true", "yes")
            try:
                sample_fps = float(qs.get("fps", ["10"])[0])
            except ValueError:
                sample_fps = 10.0

            clip_id = f"up_{time.strftime('%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
            dest_mp4 = CTX.uploads_dir / f"{clip_id}.mp4"
            remaining = length
            upload_error = False
            try:
                with open(dest_mp4, "wb") as fp:
                    while remaining > 0:
                        chunk = self.rfile.read(min(65536, remaining))
                        if not chunk:
                            break
                        fp.write(chunk)
                        remaining -= len(chunk)
            except OSError:
                upload_error = True

            if upload_error or remaining != 0:
                self._post_stream_clean = True
                self.close_connection = True
                dest_mp4.unlink(missing_ok=True)
                try:
                    self._send_json({"error": "视频上传中途断开，文件未完整接收"}, 400)
                except OSError:
                    pass
                return

            self._post_stream_clean = True
            job = CTX.job_queue.submit(dest_mp4, clip_id, title, flip_seats, sample_fps)
            self._send_json(job, 202)
            return

        if path.startswith("/api/eval/clip/"):
            clip_id = urllib.parse.unquote(path[len("/api/eval/clip/"):])
            payload = CTX.repo.get_clip_payload(clip_id)
            if not payload:
                self._send_json({}, 404)
                return
            gt_in = self._read_json_body(256 * 1024)
            try:
                validate_annotation(gt_in, payload["duration"])
                saved_gt = CTX.evaluator.save_ground_truth(clip_id, gt_in)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
                return
            except AnnotationConflict as exc:
                self._send_json({"error": str(exc)}, 409)
                return
            self._send_json(CTX.evaluator.evaluate_clip(payload, saved_gt))
            return

        if path == "/api/team/board":
            body = self._read_json_body(16384)
            if body is None:
                self._send_json({}, 400)
                return
            try:
                self._send_json(CTX.team_hub.update_group(body))
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            return

        if path in ("/api/copilot/session", "/api/copilot/analyze"):
            # Personal credentials are allowed only over the trusted TLS proxy or local loopback.
            local = self.client_address[0] == "127.0.0.1" and not self.headers.get("X-Forwarded-For")
            secure = (local or (self.client_address[0] == "127.0.0.1" and CTX.allowed_host and CTX.gate.enabled))
            owner = CTX.gate.extract_token(cookie_hdr) if CTX.gate.enabled else "local"
            token = self.headers.get("X-Cabin-Session", "")
            if path == "/api/copilot/session":
                if not secure:
                    self._send_json({}, 403)
                    return
                body = self._read_json_body(2048)
                if not isinstance(body, dict):
                    self._send_json({}, 400)
                    return
                if body.get("action") == "clear":
                    CTX.copilot_sessions.discard(token, owner)
                    self._send_json({"ok": True})
                    return
                cfg = personal_config(body.get("provider"), body.get("key"))
                if not cfg:
                    self._send_json({"error": "请检查服务商和密钥格式"}, 400)
                    return
                new_token = CTX.copilot_sessions.issue(owner, cfg)
                if not new_token:
                    self._send_json({"error": "临时连接已满，请稍后重试"}, 429)
                    return
                CTX.copilot_sessions.discard(token, owner)
                self._send_json({"token": new_token, "model_label": cfg.label,
                                 "ttl": CTX.copilot_sessions.TTL}, 200, {"Cache-Control": "no-store"})
                return
            body = self._read_json_body(2 * 1024 * 1024)
            if not isinstance(body, dict):
                self._send_json({}, 400)
                return
            personal = None
            if token:
                # Missing/expired personal keys never fall through to a shared paid credential.
                personal = (CTX.copilot_sessions.lookup(token, owner) if secure else None) or False
            # Only previously issued references can contribute visual evidence.
            # A pause releases the camera, so reading a frozen snapshot needs no live lease.
            body.pop("_observed", None)
            if (local and CTX.car_screen and not CTX.allowed_host and not body.get("clip_id")
                    and isinstance(body.get("vision_refs"), list)):
                body["_observed"] = CTX.vision.observations(body.get("client_id"), body["vision_refs"])
            elif self._video_allowed() and isinstance(body.get("clip_id"), str) and isinstance(body.get("vision_refs"), list):
                scope = (owner, body.get("client_id"), body.get("clip_id"), body.get("flip_seats") is True)
                body["_observed"] = CTX.vision.observations(scope, body["vision_refs"])
                body["_observed"].sort(key=lambda row: row["start"])
            started = time.perf_counter()
            answer = analyze_cockpit_context(body, budget=CTX.copilot_budget, personal=personal)
            answer["analysis_ms"] = round((time.perf_counter() - started) * 1000, 2)
            if answer.get("model_attempts"):
                decision = answer.get("assistant") or answer.get("intervention") or {}
                self.log_message("text attempts=%s result=%s", json.dumps(answer["model_attempts"]),
                                 decision.get("source", "rules"))
            if personal is False and token != "offline":
                answer["session_expired"] = True
            self._send_json(answer)
            return

        if path == "/api/device/vision":
            if not self._kiosk_request() or not CTX.vision_available():
                self._send_json({"ok": False}, 403)
                return
            body = self._read_json_body(1024) or {}
            cid, action = body.get("client_id"), body.get("action")
            if (not isinstance(cid, str) or not cid or action not in ("auto", "once", "ping", "off")
                    or type(body.get("flip")) is not bool
                    or (action in ("auto", "once") and body.get("consent") is not True)):
                self._send_json({"ok": False}, 400)
                return
            with CTX._live_meta_lock:
                ok = (cid == CTX._live_owner_id
                      and time.monotonic() - CTX._live_owner_seen < CTX.LIVE_OWNER_LEASE_SEC
                      and CTX.vision.control(cid, action, body["flip"]))
            self._send_json({"ok": bool(ok)}, 200 if ok else 409)
            return
        if path == "/api/device/capture":
            if not CTX.is_capture_enabled():
                self._send_json(
                    {
                        "ok": False,
                        "capture_disabled": True,
                        "error": "仅本地接入树莓派的终端开放实时摄像头抓拍",
                    },
                    403,
                )
                return
            body = self._read_json_body(4096) or {}
            try:
                res = CTX.capture_pi_live_frame(
                    flip_seats=bool(body.get("flip_seats", False)),
                    client_id=str(body.get("client_id", "")),
                    omit_image=bool(body.get("omit_image", False)),
                )
                self._send_json(res)
            except DeviceBusyError as exc:
                self._send_json({"ok": False, "busy": True, "error": str(exc)}, 409)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        if path == "/api/device/release":
            if not CTX.is_capture_enabled():
                self._send_json(
                    {
                        "ok": False,
                        "capture_disabled": True,
                        "error": "仅本地接入树莓派的终端开放实时摄像头控制",
                    },
                    403,
                )
                return
            body = self._read_json_body(1024) or {}
            self._send_json(CTX.release_pi_camera(client_id=str(body.get("client_id", ""))))
            return

        if path == "/api/device/backend":
            if not CTX.is_capture_enabled():
                self._send_json(
                    {
                        "ok": False,
                        "capture_disabled": True,
                        "error": "仅本地接入树莓派的终端开放推理后端切换",
                    },
                    403,
                )
                return
            body = self._read_json_body(1024) or {}
            try:
                res = CTX.set_pi_infer_backend(
                    profile_id=str(body.get("backend", "")),
                    client_id=str(body.get("client_id", "")),
                )
                self._send_json(res)
            except DeviceBusyError as exc:
                self._send_json({"ok": False, "busy": True, "error": str(exc)}, 409)
            except ValueError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            return

        self._send_json({}, 404)


def main() -> None:
    parser = argparse.ArgumentParser(description="智能座舱交互监测平台服务")
    parser.add_argument("--host", default=os.environ.get("CABIN_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CABIN_PORT", "18768")))
    parser.add_argument("--access-code", default=os.environ.get("CABIN_ACCESS_CODE", ""))
    parser.add_argument("--allowed-host", default=os.environ.get("CABIN_ALLOWED_HOST", ""))
    parser.add_argument("--device-token", default=os.environ.get("CABIN_DEVICE_TOKEN", ""))
    parser.add_argument("--pi-ssh-key", default=os.environ.get("CABIN_PI_SSH_KEY", ""))
    parser.add_argument(
        "--local-open",
        action="store_true",
        default=os.environ.get("CABIN_LOCAL_OPEN", "") in ("1", "true", "yes"),
        help="本机开发免密直开模式（仅在未设置 --allowed-host 时生效）",
    )
    parser.add_argument(
        "--car-screen",
        action="store_true",
        default=os.environ.get("CABIN_CAR_SCREEN", "") in ("1", "true", "yes"),
        help="树莓派车载屏模式（隐藏「开发与评测」，连接摄像头后可在「实测视频回放」和「实时摄像头推理」之间切换）",
    )
    args = parser.parse_args()

    global CTX
    # Supplying a key alone must not enable automatic legacy cloud requests.
    os.environ.setdefault("CABIN_DEMO_MODE", "unified")
    CTX = AppContext(
        access_code=args.access_code,
        allowed_host=args.allowed_host,
        device_token=args.device_token,
        pi_ssh_key=args.pi_ssh_key or None,
        local_open=args.local_open,
        car_screen=args.car_screen,
    )
    srv = ThreadingHTTPServer((args.host, args.port), CabinHTTPHandler)
    print(f"[智能座舱平台] 已启动 -> http://{args.host}:{args.port} (防扫门禁: {'开启' if CTX.gate.enabled else '本地免密'})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
