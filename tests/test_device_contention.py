import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from inference_device import reserve_device


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform.startswith("linux"), "Pi uses a Linux abstract Unix socket")
class DeviceContentionTests(unittest.TestCase):
    def test_busy_entry_points_leave_results_untouched(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "new-result"
            commands = [
                ("scripts/benchmark-pipeline.py", "--input", "unused", "--output", str(output)),
                ("scripts/benchmark-pose-cpu.py", "--rgb", "unused", "--onnx", "unused",
                 "--tiny", "unused", "--ncnn-param", "unused", "--ncnn-bin", "unused",
                 "--output", str(output)),
                ("run-pi.py", "--tag", str(output)),
            ]
            with reserve_device():
                for script, *args in commands:
                    with self.subTest(script=script):
                        result = subprocess.run([sys.executable, "-O", str(ROOT / script), *args],
                                                capture_output=True, text=True, timeout=15)
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("推理已被占用", result.stderr)
                        self.assertFalse(output.exists())
            with reserve_device() as fd:
                self.assertGreaterEqual(fd, 0)
