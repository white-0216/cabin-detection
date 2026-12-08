import http.client
import json
import socket
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

CABIN_PLATFORM_DIR = Path(__file__).resolve().parents[1]
if str(CABIN_PLATFORM_DIR) not in sys.path:
    sys.path.insert(0, str(CABIN_PLATFORM_DIR))

import server  # noqa: E402


class CabinPlatformRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_ctx = server.CTX
        self.ctx = server.AppContext("", "", "", None, local_open=True, car_screen=True)
        # 确保测试完全离线、不探测真实 192.168.137.42
        self.ctx.pi_bridge.enable_lan_probe = False
        server.CTX = self.ctx
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.CabinHTTPHandler)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        server.CTX = self._orig_ctx

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            with err:
                return err.code, json.loads(err.read().decode("utf-8"))

    def _get_json(self, path: str) -> tuple[int, dict]:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            with err:
                return err.code, json.loads(err.read().decode("utf-8"))

    def test_p2_non_owner_release_does_not_block_or_reset_active_client(self) -> None:
        """[P2-1] B 收到 409 后发出 release（无论带 B 标识还是匿名）均不等待 A、不重置帧号与摄像头。"""
        release_calls = 0

        def fake_infer(raw_jpg: bytes, source_desc: str, flip_seats: bool = False) -> dict:
            self.ctx.engine._live_seq += 1
            return {
                "ok": True,
                "seq": self.ctx.engine._live_seq,
                "source": source_desc,
                "infer_ms": 80,
                "fps_equiv": 12.5,
                "pose_size": [1280, 720],
                "image_data_url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC",
                "hardware": None,
                "frame": {"time": 0, "driver_present": True, "codriver_present": False},
            }

        def fake_release(engine=None) -> None:
            nonlocal release_calls
            release_calls += 1
            if engine is not None:
                engine.reset_live_state()

        gate_entered = threading.Event()
        gate_allow_finish = threading.Event()

        def controlled_capture(pi_bridge, pi_ssh_key=None):
            if self.ctx.engine._live_seq == 8:
                gate_entered.set()
                gate_allow_finish.wait(timeout=3.0)
            return b"FAKE_JPEG_DATA", "mock-cam"

        with patch.object(self.ctx.pi_bridge, "has_local_v4l2_camera", return_value=True), \
             patch.object(server, "capture_pi_camera_jpeg", side_effect=controlled_capture), \
             patch.object(server, "release_local_camera", side_effect=fake_release), \
             patch.object(self.ctx.engine, "infer_single_jpeg", side_effect=fake_infer):

            # 1) 客户端 A 连续推进到第 #8 帧
            for expected in range(1, 9):
                st, body = self._post_json("/api/device/capture", {"flip_seats": False, "client_id": "client-A"})
                self.assertEqual(st, 200)
                self.assertEqual(body["seq"], expected)

            # 2) 客户端 A 发起第 #9 帧并在服务端模拟挂起
            a_result = {}

            def run_a_frame9():
                a_result["status"], a_result["body"] = self._post_json(
                    "/api/device/capture", {"flip_seats": False, "client_id": "client-A"}
                )

            t_a = threading.Thread(target=run_a_frame9)
            t_a.start()
            self.assertTrue(gate_entered.wait(timeout=2.0))

            # 3) 客户端 B 抓拍立即返回 409
            t0 = time.monotonic()
            st_b, body_b = self._post_json("/api/device/capture", {"flip_seats": False, "client_id": "client-B"})
            dt_busy_ms = (time.monotonic() - t0) * 1000.0
            self.assertEqual(st_b, 409)
            self.assertTrue(body_b.get("busy"))
            self.assertLess(dt_busy_ms, 250.0)

            # 4) B 发出暂停 release（分别测试带 client-B 与无 client_id），必须立即返回且不阻塞 A、不重置相机
            for rel_payload in ({"client_id": "client-B"}, {}):
                t1 = time.monotonic()
                st_rel, body_rel = self._post_json("/api/device/release", rel_payload)
                dt_rel_ms = (time.monotonic() - t1) * 1000.0
                self.assertEqual(st_rel, 200)
                self.assertFalse(body_rel.get("released"))
                self.assertLess(dt_rel_ms, 250.0)
            self.assertEqual(release_calls, 0)

            # 5) 放行 A 的第 #9 帧，并测试 A 帧间空档 B 再发 release 仍不可重置 A
            gate_allow_finish.set()
            t_a.join(timeout=2.0)
            self.assertEqual(a_result["status"], 200)
            self.assertEqual(a_result["body"]["seq"], 9)

            st_rel2, body_rel2 = self._post_json("/api/device/release", {"client_id": "client-B"})
            self.assertEqual(st_rel2, 200)
            self.assertFalse(body_rel2.get("released"))
            self.assertEqual(release_calls, 0)

            # A 下一帧必须接着 #0009 -> #0010，而不是回退到 #0001
            st_10, body_10 = self._post_json("/api/device/capture", {"flip_seats": False, "client_id": "client-A"})
            self.assertEqual(st_10, 200)
            self.assertEqual(body_10["seq"], 10)

            # 6) 只有真正的采集归属方 client-A 暂停释放，才会关闭相机并归零帧号
            st_rel_a, body_rel_a = self._post_json("/api/device/release", {"client_id": "client-A"})
            self.assertEqual(st_rel_a, 200)
            self.assertTrue(body_rel_a.get("released"))
            self.assertEqual(release_calls, 1)
            self.assertEqual(self.ctx.engine._live_seq, 0)

            # 7) 验证同一 HTTP/1.1 持久连接上先 release 再 capture 不会出现 501 粘包错误
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                conn.request("POST", "/api/device/release", body='{"client_id":"client-A"}', headers={"Content-Type": "application/json"})
                r1 = conn.getresponse()
                r1.read()
                self.assertEqual(r1.status, 200)

                conn.request("POST", "/api/device/capture", body='{"flip_seats":false,"client_id":"client-A"}', headers={"Content-Type": "application/json"})
                r2 = conn.getresponse()
                d2 = json.loads(r2.read().decode("utf-8"))
                self.assertEqual(r2.status, 200)
                self.assertEqual(d2["seq"], 1)
            finally:
                conn.close()

    def test_p2_capture_disabled_without_local_pi(self) -> None:
        """[P2-2] 未接入本地树莓派（及云端）时，clips/status 均返回 capture_enabled=false 且 capture/release 返回 403。"""
        with patch.object(self.ctx.pi_bridge, "has_local_v4l2_camera", return_value=False):
            st_clips, clips_data = self._get_json("/api/clips")
            self.assertEqual(st_clips, 200)
            self.assertFalse(clips_data.get("capture_enabled"))

            st_dev, dev_data = self._get_json("/api/device/status")
            self.assertEqual(st_dev, 200)
            self.assertFalse(dev_data.get("capture_enabled"))

            st_cap, cap_data = self._post_json("/api/device/capture", {"flip_seats": False, "client_id": "c1"})
            self.assertEqual(st_cap, 403)
            self.assertTrue(cap_data.get("capture_disabled"))

            st_rel, rel_data = self._post_json("/api/device/release", {"client_id": "c1"})
            self.assertEqual(st_rel, 403)
            self.assertTrue(rel_data.get("capture_disabled"))

    def test_p3_aborted_video_upload_cleans_up_and_skips_queue(self) -> None:
        """[P3] /api/upload 上传中途断开（未达到 Content-Length），不得入队且清理残缺文件。"""
        before_files = set(server.UPLOADS_DIR.glob("*.mp4"))
        submitted_calls = []

        def record_submit(*args, **kwargs):
            submitted_calls.append((args, kwargs))
            return {"job_id": "should-not-exist"}

        with patch.object(self.ctx.job_queue, "submit", side_effect=record_submit):
            sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
            try:
                req = (
                    "POST /api/upload?filename=broken.mp4&fps=10 HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.port}\r\n"
                    "Content-Type: video/mp4\r\n"
                    "Content-Length: 4096\r\n"
                    "\r\n"
                ).encode("ascii") + (b"\x00" * 512)
                sock.sendall(req)
                sock.shutdown(socket.SHUT_WR)
                raw_resp = b""
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    raw_resp += chunk
            finally:
                sock.close()

        self.assertIn(b"400", raw_resp.splitlines()[0])
        self.assertEqual(submitted_calls, [])
        after_files = set(server.UPLOADS_DIR.glob("*.mp4"))
        self.assertEqual(after_files, before_files)


if __name__ == "__main__":
    unittest.main(verbosity=2)
