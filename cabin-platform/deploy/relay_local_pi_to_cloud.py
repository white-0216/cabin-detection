#!/usr/bin/env python3
"""
网线直连树莓派 -> 线上域名 (https://cabin.twzz.top) 实时中继桥接脚本
当树莓派通过网线直连在电脑 (192.168.137.42) 但未开启外网共享时，
在电脑端运行本脚本即可将树莓派 USB 摄像头 (/dev/video0) 画面实时同步至 https://cabin.twzz.top！
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path


def grab_pi_jpeg(pi_ip: str, ssh_key: str) -> bytes | None:
    cmd = [
        "ssh", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=3",
        "-i", ssh_key, f"piadmin@{pi_ip}",
        "ffmpeg -hide_banner -loglevel error -f v4l2 -video_size 1280x720 -i /dev/video0 -frames:v 1 -f image2pipe -vcodec mjpeg -q:v 5 -",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=10)
    if res.returncode == 0 and len(res.stdout) > 1000:
        return res.stdout
    return None


def push_once(cloud_url: str, token: str, pi_ip: str, ssh_key: str) -> bool:
    jpg = grab_pi_jpeg(pi_ip, ssh_key)
    if not jpg:
        return False
    payload = {
        "device": "Raspberry Pi 5 Model B Rev 1.1",
        "camera": "USB 摄像头 /dev/video0 (1280x720 实机中继)",
        "ip": pi_ip,
        "jpeg_base64": base64.b64encode(jpg).decode("ascii"),
    }
    req = urllib.request.Request(
        f"{cloud_url.rstrip('/')}/api/device/push",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Device-Token": token,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status == 200


def main() -> None:
    default_key = str(Path.home() / ".ssh" / "pi-recovery-2026-11-09" / "id_ed25519")
    parser = argparse.ArgumentParser(description="将网线直连树莓派摄像头实时同步至线上平台")
    parser.add_argument("--url", default=os.environ.get("CABIN_CLOUD_URL", "https://cabin.twzz.top"))
    parser.add_argument("--token", default=os.environ.get("CABIN_DEVICE_TOKEN", ""))
    parser.add_argument("--pi-ip", default="192.168.137.42")
    parser.add_argument("--ssh-key", default=default_key)
    parser.add_argument("--once", action="store_true", help="仅推送一帧验证连通性后退出")
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()

    if args.once:
        ok = push_once(args.url, args.token, args.pi_ip, args.ssh_key)
        print("[树莓派云同步]", "单帧推送成功" if ok else "单帧推送失败")
        return

    print(f"[树莓派云同步] 正在将 {args.pi_ip} (/dev/video0) 同步至 {args.url} (按 Ctrl+C 结束)…")
    while True:
        try:
            ok = push_once(args.url, args.token, args.pi_ip, args.ssh_key)
            print("[树莓派云同步]", time.strftime("%H:%M:%S"), "已同步实时帧" if ok else "未获取到摄像头画面")
        except KeyboardInterrupt:
            break
        except Exception as exc:
            print("[树莓派云同步] 网络重试:", exc)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
