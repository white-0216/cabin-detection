"""Linux-wide exclusion for the Pi video batch, web worker and run-pi entry points."""
from contextlib import contextmanager
from pathlib import Path
import errno
import socket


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
                if entry.read_text().strip() == "person_pipeline" and (
                        entry.parent / "cmdline").read_bytes().split(b"\0")[0].endswith(b"person_pipeline_app"):
                    raise RuntimeError("已有推理进程，请先在原入口停止任务")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
        yield lock.fileno()
