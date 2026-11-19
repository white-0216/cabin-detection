"""Linux-wide exclusion for the Pi video batch, web worker and run-pi entry points."""
from contextlib import contextmanager
from pathlib import Path
import errno
import socket
import shutil
import subprocess


@contextmanager
def reserve_device():
    # An abstract Unix socket disappears automatically when its last owner exits.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as lock:
        try:
            lock.bind("\0cabin-detection-inference-v1")
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                raise RuntimeError("树莓派推理已被占用，请等待或与组员协调") from exc
            raise
        # Older releases and raw binary callers do not acquire the lock.
        for entry in Path("/proc").glob("[0-9]*/comm"):
            try:
                if entry.read_bytes().strip() == b"person_pipeline" and (
                        entry.parent / "cmdline").read_bytes().split(b"\0")[0].endswith(b"person_pipeline_app"):
                    raise RuntimeError("已有推理进程，请先在原入口停止任务")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
        yield lock.fileno()


@contextmanager
def reserve_offline_device():
    with reserve_device() as device_fd:
        # Older installed services can start a worker without taking the lock.
        if shutil.which("systemctl"):
            for unit in ("cabin-cloud-agent.service", "cabin-display.service"):
                if subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0:
                    raise RuntimeError(f"{unit} 已启动，请先协调测试时段并停止该服务")
        yield device_fd
