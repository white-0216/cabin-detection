"""
树莓派 5 实时设备桥接器（engine/pi_bridge.py）
支持三种工作态势无缝切换：
1. 局域网直连探活：当电脑通过网线连接树莓派（默认 192.168.137.42）时，实时检测 SSH/TCP 在线延迟与摄像头状态
2. 云端反向心跳：树莓派有外网时可向 /api/device/push 推送实时帧遥测与 JPEG 快照，全球队友打开 cabin.twzz.top 同步可见
3. 免硬件仿真流：当树莓派断电离线时，自动回放高保真座舱实时遥测流，保障前端组与大模型组随时联调
"""
from __future__ import annotations

import base64
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional


_HW_METRICS_LOCK = threading.Lock()
_HW_METRICS_AT: float = 0.0
_HW_METRICS_CACHE: Dict[str, Optional[float]] = {
    "cpu_temp_c": None,
    "rss_mb": None,
    "cpu_freq_ghz": None,
}


def read_local_hardware_metrics(ttl_sec: float = 0.8) -> Dict[str, Optional[float]]:
    """读取树莓派本机实时核心温度 (°C)、当前推理进程内存占用 (MB) 与主频 (GHz)，带 0.8s 轻量缓存避免高频推理热路径重复打开 /proc。"""
    global _HW_METRICS_AT, _HW_METRICS_CACHE
    now = time.monotonic()
    if ttl_sec > 0 and _HW_METRICS_AT > 0.0 and (now - _HW_METRICS_AT) < ttl_sec:
        return dict(_HW_METRICS_CACHE)
    temp_c: Optional[float] = None
    rss_mb: Optional[float] = None
    freq_ghz: Optional[float] = None
    if os.name != "nt":
        try:
            raw_t = Path("/sys/class/thermal/thermal_zone0/temp").read_text("utf-8").strip()
            temp_c = round(int(raw_t) / 1000.0, 1)
        except Exception:
            pass
        try:
            for line in Path("/proc/self/status").read_text("utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    rss_mb = round(kb / 1024.0, 1)
                    break
        except Exception:
            pass
        try:
            raw_f = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read_text("utf-8").strip()
            freq_ghz = round(int(raw_f) / 1_000_000.0, 2)
        except Exception:
            pass
    res = {
        "cpu_temp_c": temp_c,
        "rss_mb": rss_mb,
        "cpu_freq_ghz": freq_ghz,
    }
    with _HW_METRICS_LOCK:
        _HW_METRICS_CACHE = res
        _HW_METRICS_AT = now
    return dict(res)


class PiDeviceBridge:
    def __init__(
        self,
        lan_ip: str = "192.168.137.42",
        lan_port: int = 22,
        enable_lan_probe: bool = True,
        terminal_mode: str = "web_full",
        pi_ssh_key: Optional[str] = None,
    ) -> None:
        self.lan_ip = lan_ip
        self.lan_port = lan_port
        self.enable_lan_probe = enable_lan_probe
        self.terminal_mode = terminal_mode
        self.pi_ssh_key = pi_ssh_key
        self._lock = threading.Lock()
        self._probe_lock = threading.Lock()
        self._last_lan_check = 0.0
        self._lan_online = False
        self._lan_rtt_ms: Optional[float] = None
        self._pushed_telemetry: Optional[Dict[str, Any]] = None
        self._pushed_at: float = 0.0
        self._pushed_jpeg_b64: Optional[str] = None

    @staticmethod
    def is_raspberry_pi_host() -> bool:
        """校验当前宿主机是否为真实树莓派硬件，避免普通 Linux 笔记本因存在 /dev/video0 误开放抓取。"""
        if os.name == "nt":
            return False
        for model_path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
            try:
                txt = Path(model_path).read_text("utf-8", errors="ignore").replace("\x00", "").strip().lower()
                if "raspberry pi" in txt:
                    return True
            except OSError:
                continue
        return False

    @classmethod
    def has_local_v4l2_camera(cls) -> bool:
        return cls.is_raspberry_pi_host() and os.path.exists("/dev/video0")

    def _resolve_ssh_key(self) -> Optional[Path]:
        if self.pi_ssh_key:
            key = Path(self.pi_ssh_key).expanduser()
        else:
            key = Path.home() / ".ssh" / "pi-recovery-2026-11-09" / "id_ed25519"
        return key if key.is_file() else None

    def ssh_command(self, remote_command: str) -> list[str]:
        key = self._resolve_ssh_key()
        if key is None:
            raise FileNotFoundError("未找到树莓派 SSH 登录密钥")
        return [
            "ssh", "-n", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
            "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=2",
            "-p", str(self.lan_port), "-i", str(key), f"piadmin@{self.lan_ip}", remote_command,
        ]

    def _probe_lan(self) -> None:
        if not self.enable_lan_probe:
            return
        # /api/clips 与 /api/device/status 并行启动时共享同一次探测结果。
        with self._probe_lock:
            ttl = 20.0 if self._lan_online else 6.0
            if self._last_lan_check and time.monotonic() - self._last_lan_check < ttl:
                return
            rtt = self._verify_lan_camera()
            with self._lock:
                self._lan_online = rtt is not None
                self._lan_rtt_ms = rtt
                self._last_lan_check = time.monotonic()

    def _verify_lan_camera(self) -> Optional[float]:
        t0 = time.perf_counter()
        try:
            command = self.ssh_command(
                "tr -d '\\0' < /proc/device-tree/model && echo && test -e /dev/video0 && echo VIDEO0_OK"
            )
            with socket.create_connection((self.lan_ip, self.lan_port), timeout=0.6):
                rtt = round((time.perf_counter() - t0) * 1000.0, 1)
            verify = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3.5,
            )
            lines = verify.stdout.strip().splitlines()
            if verify.returncode == 0 and len(lines) == 2 and lines[0].lower().startswith("raspberry pi") and lines[1] == "VIDEO0_OK":
                return rtt
        except (OSError, subprocess.TimeoutExpired):
            pass
        return None

    def ingest_push(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self._pushed_at = time.time()
            if "jpeg_base64" in payload and payload["jpeg_base64"]:
                self._pushed_jpeg_b64 = str(payload["jpeg_base64"])
            frame_info = {k: v for k, v in payload.items() if k != "jpeg_base64"}
            self._pushed_telemetry = frame_info
        return {"ok": True, "received_at": self._pushed_at}

    def is_capture_enabled(self) -> bool:
        """仅当树莓派本机接有摄像头或本机网线直连树莓派时开放实时摄像头抓拍。"""
        if self.has_local_v4l2_camera():
            return True
        if not self.enable_lan_probe:
            return False
        self._probe_lan()
        with self._lock:
            return bool(self._lan_online)

    def get_status(self) -> Dict[str, Any]:
        if self.has_local_v4l2_camera():
            return {
                "online": True,
                "capture_enabled": True,
                "mjpeg_stream": bool(os.name != "nt" and os.path.exists("/dev/video0")),
                "mode": "local_v4l2",
                "terminal_mode": self.terminal_mode,
                "mode_label": "树莓派 5 本机摄像头就绪",
                "device": "Raspberry Pi 5 本机车载终端",
                "camera": "本机 USB 摄像头 /dev/video0",
                "ip": "127.0.0.1",
                "rtt_ms": 0.2,
                "last_seen_sec": 0.0,
                "telemetry": None,
                "has_snapshot": False,
                "hardware": read_local_hardware_metrics(),
            }
        self._probe_lan()
        now = time.time()
        with self._lock:
            lan_ok = bool(self._lan_online)
            push_fresh = (now - self._pushed_at) < 15.0 and self._pushed_telemetry is not None
            if push_fresh:
                return {
                    "online": True,
                    "capture_enabled": lan_ok,
                    "mode": "cloud_push",
                    "terminal_mode": self.terminal_mode,
                    "mode_label": "树莓派 5 实时推流在线",
                    "device": self._pushed_telemetry.get("device", "Raspberry Pi 5 (aarch64)"),
                    "camera": self._pushed_telemetry.get("camera", "/dev/video0"),
                    "ip": self._pushed_telemetry.get("ip", self.lan_ip),
                    "rtt_ms": self._lan_rtt_ms,
                    "last_seen_sec": round(now - self._pushed_at, 1),
                    "telemetry": self._pushed_telemetry,
                    "has_snapshot": bool(self._pushed_jpeg_b64),
                    "hardware": self._pushed_telemetry.get("hardware"),
                }
            if lan_ok:
                return {
                    "online": True,
                    "capture_enabled": True,
                    "mode": "lan_connected",
                    "terminal_mode": self.terminal_mode,
                    "mode_label": "树莓派 5 网线直连在线",
                    "device": "Raspberry Pi 5 Model B Rev 1.1",
                    "camera": "USB 摄像头 /dev/video0 已就绪",
                    "ip": self.lan_ip,
                    "rtt_ms": self._lan_rtt_ms,
                    "last_seen_sec": 0.0,
                    "telemetry": None,
                    "has_snapshot": False,
                    "hardware": None,
                }
            return {
                "online": False,
                "capture_enabled": False,
                "mode": "standin_ready",
                "terminal_mode": self.terminal_mode,
                "mode_label": "云端替身推理引擎就绪（树莓派未接入）",
                "device": "六模型 ONNX 免硬件替身引擎",
                "camera": "支持本地/云端 MP4 上传逐帧实测",
                "ip": self.lan_ip,
                "rtt_ms": None,
                "last_seen_sec": None,
                "telemetry": None,
                "has_snapshot": False,
                "hardware": None,
            }

    def get_latest_snapshot(self) -> Optional[bytes]:
        with self._lock:
            if not self._pushed_jpeg_b64:
                return None
            try:
                return base64.b64decode(self._pushed_jpeg_b64)
            except Exception:
                return None
