#!/usr/bin/env python3
"""
树莓派 5 远端云同步推送脚本（可选部署在树莓派上）
当树莓派接入互联网时运行本脚本，可将 /dev/video0 快照与设备遥测周期性推送至 https://cabin.twzz.top
"""
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.pi_bridge import read_local_hardware_metrics, resolve_local_v4l2_device  # noqa: E402

CLOUD_URL = os.environ.get("CABIN_PUSH_URL", "https://cabin.twzz.top/api/device/push")
DEVICE_TOKEN = os.environ.get("CABIN_DEVICE_TOKEN", "")
INTERVAL_SEC = float(os.environ.get("CABIN_PUSH_INTERVAL", "2.5"))


def grab_jpeg():
    cam_dev = resolve_local_v4l2_device() or "/dev/video0"
    res = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "v4l2", "-video_size", "1280x720", "-i", cam_dev,
            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "5", "-",
        ],
        capture_output=True,
        timeout=8,
    )
    return (res.stdout if res.returncode == 0 and len(res.stdout) > 1000 else None), cam_dev


def main():
    print(f"[pi-push] 开始向 {CLOUD_URL} 推送树莓派 5 实时快照与板载 PMIC 功率遥测…")
    while True:
        try:
            jpg, cam_dev = grab_jpeg()
            payload = {
                "device": "Raspberry Pi 5 Model B Rev 1.1",
                "camera": f"{cam_dev} (1280x720)",
                "ip": "192.168.137.42",
                "hardware": read_local_hardware_metrics(),
                "jpeg_base64": base64.b64encode(jpg).decode("ascii") if jpg else "",
            }
            req = urllib.request.Request(
                CLOUD_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Device-Token": DEVICE_TOKEN,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as r:
                r.read()
        except Exception as e:
            print("[pi-push] 推送重试:", e)
        time.sleep(INTERVAL_SEC)


if __name__ == "__main__":
    main()
