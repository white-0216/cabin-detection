"""Run files sequentially on Pi. Save actual frame states and changes for review."""
import argparse
from datetime import datetime, timezone
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "live-web"))
from inference_device import reserve_device
from observations import changes, observe

EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}


def digest(path):
    with path.open("rb") as data:
        sha = hashlib.sha256()
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def timestamps(video):
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
               "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(video)]
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    if proc.returncode or proc.stderr.strip():
        raise ValueError(proc.stderr.strip() or "ffprobe failed")
    frames = json.loads(proc.stdout)["frames"]
    if not frames:
        raise ValueError("视频没有可解码的帧")
    pts = [float(frame["best_effort_timestamp_time"]) if "best_effort_timestamp_time" in frame else None
           for frame in frames]
    origin = pts[0]
    return [round(value - origin, 6) if origin is not None and value is not None and
            math.isfinite(value) and math.isfinite(origin) else None for value in pts]


def export_events(folder, times, profile):
    previous = None
    total_ms = 0
    count = 0
    with (folder / "frames.jsonl").open(encoding="utf-8") as frames, (
            folder / "events.jsonl").open("w", encoding="utf-8") as output:
        for index, (line, timing) in enumerate(zip_longest(frames, enumerate(times))):
            if line is None or timing is None:
                raise ValueError(f"源视频与推理输出帧数不一致，首个不匹配位置 {index}")
            frame = json.loads(line)
            ui = frame["ui_state"]
            if ui["frame_id"] != index:
                raise ValueError(f"第 {index} 帧缺失或顺序错误")
            fields = observe(ui, profile)
            events = changes(previous, fields, frame_id=index, time_s=timing[1],
                             time_basis="video_pts", source="video", profile=profile, synthetic=False)
            for event in events:
                output.write(json.dumps(event, ensure_ascii=False) + "\n")
            count += len(events)
            total_ms += frame["processing_ms"]
            previous = fields
    return {"frames": len(times), "events": count, "mean_processing_ms": total_ms / len(times)}


def process_video(video, folder, args, config, device_fd):
    times = timestamps(video)
    save(folder / "frame-times.json", times)
    command = [v.replace("{ROOT}", str(ROOT)) for v in config["args"]]
    for flag in ("--max-frames", "--save-video"):
        pos = command.index(flag)
        del command[pos:pos+2]
    command[command.index("--video") + 1] = str(video.resolve())
    command[command.index("--ui-state-file") + 1] = str(folder / "ui_state.json")
    if not args.sample_calibration:
        command[command.index("--front-seat-roi-file") + 1] = str(folder / "unconfigured-roi")
        for flag in ("--camera-param-file", "--camera-param-profile"):
            if flag in command:
                pos = command.index(flag)
                del command[pos:pos+2]
    if args.save_video:
        command.extend(["--save-video", str(folder / "annotated.mp4")])
    env = {k: v for k, v in os.environ.items() if not k.startswith("DMS_")}
    env.update({k: v.replace("{ROOT}", str(ROOT)) for k, v in config["env_overrides"].items()})
    env["DMS_BATCH_UI_JSONL"] = str(folder / "frames.jsonl")
    with (folder / "inference.log").open("w") as log:
        subprocess.run(command, env=env, cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                       timeout=args.timeout, check=True, pass_fds=(device_fd,))
    if not (folder / "frames.jsonl").exists():
        raise ValueError("缺少逐帧输出，请在当前版本执行 sh build.sh 并查看 inference.log")
    result = export_events(folder, times, args.profile)
    if args.save_video and not (folder / "annotated.mp4").stat().st_size:
        raise ValueError("标注视频为空")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="视频或目录（只读第一层）")
    parser.add_argument("--profile", choices=["pose", "full"], default="pose")
    parser.add_argument("--output", type=Path, help="新结果目录，默认 results/batch/<时间和编号>")
    parser.add_argument("--sample-calibration", action="store_true", help="使用仓库车内示例的机位参数")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--timeout", type=int, default=3600, help="每个视频模型运行秒数上限")
    args = parser.parse_args()
    videos = []
    for path in args.inputs:
        if path.is_dir():
            videos.extend(p for p in sorted(path.iterdir()) if p.suffix.lower() in EXTENSIONS and p.is_file())
        else:
            videos.append(path)
    if not videos or args.timeout <= 0:
        parser.error("需要视频和正数超时")
    if not sys.platform.startswith("linux") or not shutil.which("ffprobe"):
        parser.error("真实推理需要树莓派 Linux 和 ffprobe")
    config_path = ROOT / "config" / (args.profile + ".json")
    config = json.loads(config_path.read_text())
    binary = Path(config["args"][0].replace("{ROOT}", str(ROOT)))
    if not binary.is_file():
        parser.error("当前版本尚未编译，请执行 sh build.sh")
    # Installed releases can predate the shared lock and accept a job at any time.
    if shutil.which("systemctl"):
        for unit in ("cabin-cloud-agent.service", "cabin-display.service"):
            if subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0:
                parser.error(f"{unit} 已启动，请先协调测试时段并停止该服务")
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              text=True, capture_output=True) if shutil.which("git") else None
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
    out = (args.output or ROOT / "results/batch" / run_id).resolve()
    report = {"version": 1, "run_id": run_id, "profile": args.profile, "sample_calibration": args.sample_calibration,
              "git_commit": revision.stdout.strip() if revision and not revision.returncode else None,
              "binary_sha256": digest(binary), "config_sha256": digest(config_path), "jobs": []}
    with reserve_device() as device_fd:
        out.mkdir(parents=True, exist_ok=False)
        print(out, flush=True)
        for index, video in enumerate(videos, 1):
            folder = out / f"{index:03d}"
            folder.mkdir()
            job = {"folder": folder.name, "file": video.name, "status": "running"}
            report["jobs"].append(job)
            save(out / "summary.json", report)
            started = time.monotonic()
            try:
                job["input_sha256"] = digest(video)
                job.update(process_video(video, folder, args, config, device_fd), status="completed")
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                job.update(status="error", error=str(exc))
            except KeyboardInterrupt:
                job.update(status="interrupted")
                raise
            finally:
                job["wall_s"] = round(time.monotonic() - started, 3)
                save(out / "summary.json", report)
                print(folder.name, video.name, job["status"], flush=True)
    return int(any(job["status"] != "completed" for job in report["jobs"]))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError) as exc:
        sys.exit(str(exc))
