import http.client
import json
import socket
import subprocess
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

import engine.pi_bridge as pi_bridge_mod  # noqa: E402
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

    def test_p2_non_pi_linux_and_bare_ssh_port_rejected(self) -> None:
        """[P2] 普通有摄像头的 Linux 电脑、或同网段非树莓派设备仅开放 TCP 22，不得被识别为树莓派。"""
        # 1) 模拟普通 Linux 笔记本：/dev/video0 存在但设备树非 Raspberry Pi
        bridge = pi_bridge_mod.PiDeviceBridge(enable_lan_probe=False)
        with patch.object(pi_bridge_mod.os, "name", "posix"), \
             patch.object(pi_bridge_mod.PiDeviceBridge, "is_raspberry_pi_host", return_value=False), \
             patch.object(pi_bridge_mod.Path, "exists", return_value=True):
            self.assertFalse(bridge.has_local_v4l2_camera())
            self.assertFalse(bridge.is_capture_enabled())

        # 2) 模拟“存在 /dev/video0 且型号确为 Raspberry Pi”才允许
        with patch.object(pi_bridge_mod.os, "name", "posix"), \
             patch.object(pi_bridge_mod.PiDeviceBridge, "is_raspberry_pi_host", return_value=True), \
             patch.object(pi_bridge_mod.Path, "exists", return_value=True):
            self.assertTrue(bridge.has_local_v4l2_camera())
            self.assertTrue(bridge.is_capture_enabled())

        # 3) 模拟局域网固定 IP 开放了某个普通 TCP 22 端口但未持有匹配密钥/未通过树莓派校验
        dummy_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        dummy_srv.bind(("127.0.0.1", 0))
        dummy_srv.listen(2)
        try:
            dummy_port = dummy_srv.getsockname()[1]
            bridge_lan = pi_bridge_mod.PiDeviceBridge(
                lan_ip="127.0.0.1",
                lan_port=dummy_port,
                enable_lan_probe=True,
                pi_ssh_key=str(CABIN_PLATFORM_DIR / "nonexistent_key"),
            )
            with patch.object(pi_bridge_mod.PiDeviceBridge, "has_local_v4l2_camera", return_value=False), \
                 patch.object(pi_bridge_mod.PiDeviceBridge, "_resolve_ssh_key", return_value=None):
                self.assertFalse(bridge_lan.is_capture_enabled())
                self.assertEqual(bridge_lan.get_status()["mode"], "standin_ready")
        finally:
            dummy_srv.close()

    def test_verified_ssh_peer_is_required_for_both_probe_and_fresh_capture(self) -> None:
        bridge = pi_bridge_mod.PiDeviceBridge(lan_port=2222, pi_ssh_key=__file__)
        model = "Raspberry Pi 5 Model B\nVIDEO0_OK\n"
        jpeg = b"j" * 1501
        bridge.ingest_push({"jpeg_base64": "Y2FjaGVk"})
        with patch.object(bridge, "has_local_v4l2_camera", return_value=False), \
             patch.object(pi_bridge_mod.socket, "create_connection"), \
             patch.object(subprocess, "run") as run:
            for result in (subprocess.CompletedProcess([], 255, model),
                           subprocess.CompletedProcess([], 0, "Laptop\nVIDEO0_OK\n")):
                bridge._last_lan_check = 0
                run.reset_mock()
                run.return_value = result
                self.assertFalse(bridge.is_capture_enabled())
                with self.assertRaises(RuntimeError):
                    server.capture_pi_camera_jpeg(bridge)
                run.assert_called_once()
            bridge._last_lan_check = 0
            run.side_effect = [
                subprocess.CompletedProcess([], 0, model),
                subprocess.CompletedProcess([], 0, jpeg),
                subprocess.CompletedProcess([], 255, b""),
            ]
            self.assertTrue(bridge.is_capture_enabled())
            self.assertEqual(server.capture_pi_camera_jpeg(bridge)[0], jpeg)
            with self.assertRaises(RuntimeError):
                server.capture_pi_camera_jpeg(bridge)
            probe, capture, rejected_capture = [c.args[0] for c in run.call_args_list[-3:]]
            self.assertEqual(probe[:-1], capture[:-1])
            self.assertEqual(capture, rejected_capture)
            self.assertIn("StrictHostKeyChecking=yes", capture)
            self.assertEqual(capture[capture.index("-p") + 1], "2222")

    def test_expired_lease_resets_all_inference_history_before_handoff(self) -> None:
        engine = self.ctx.engine

        def infer(*args, **kwargs):
            engine._live_seq += 1
            return {"seq": engine._live_seq}

        with patch.object(server, "capture_pi_camera_jpeg", return_value=(b"jpg", "mock")), \
             patch.object(engine, "infer_single_jpeg", side_effect=infer):
            self.ctx.capture_pi_live_frame(client_id="a")
            engine._live_attr_cache["driver"] = ("previous", "previous")
            belt = engine._live_belt_voters["driver"]
            hands = engine._live_hand_tracker
            with self.assertRaises(server.DeviceBusyError):
                self.ctx.capture_pi_live_frame(client_id="b")
            self.ctx._live_owner_seen -= self.ctx.LIVE_OWNER_LEASE_SEC + 1
            self.assertEqual(self.ctx.capture_pi_live_frame(client_id="b")["seq"], 1)
            self.assertEqual(engine._live_attr_cache["driver"], ("unknown", "unknown"))
            self.assertIsNot(engine._live_belt_voters["driver"], belt)
            self.assertIsNot(engine._live_hand_tracker, hands)
            self.assertFalse(self.ctx.release_pi_camera("a")["released"])
            self.assertEqual(self.ctx.capture_pi_live_frame(client_id="b")["seq"], 2)

    def test_public_mode_disables_capture_even_on_pi_hardware(self) -> None:
        self.ctx.allowed_host = "cabin.example.test"
        with patch.object(self.ctx.pi_bridge, "has_local_v4l2_camera", return_value=True):
            self.assertFalse(self.ctx.is_capture_enabled())
            self.assertFalse(self.ctx.get_device_status()["capture_enabled"])

    def test_p2_lease_ownership_and_mid_capture_owner_release(self) -> None:
        """[P2] 验证：1) 租期内两帧空隙 B 无法接管；2) B 暂停不阻塞不重置 A；3) A 在途暂停能释放；4) 同连接 release->capture 无 501。"""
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
        slow_on_seq = {"target": 4}

        def controlled_capture(pi_bridge, pi_ssh_key=None):
            if self.ctx.engine._live_seq + 1 == slow_on_seq["target"]:
                gate_entered.set()
                gate_allow_finish.wait(timeout=3.0)
            return b"FAKE_JPEG_DATA", "mock-cam"

        with patch.object(self.ctx.pi_bridge, "has_local_v4l2_camera", return_value=True), \
             patch.object(server, "capture_pi_camera_jpeg", side_effect=controlled_capture), \
             patch.object(server, "release_local_camera", side_effect=fake_release), \
             patch.object(self.ctx.engine, "infer_single_jpeg", side_effect=fake_infer):

            # 1) A 捕获第 #1、#2 帧
            for expected in (1, 2):
                st, body = self._post_json("/api/device/capture", {"flip_seats": False, "client_id": "client-A"})
                self.assertEqual(st, 200)
                self.assertEqual(body["seq"], expected)

            # 2) 在 A 的两帧空隙（锁空闲但处于 10s 租期内）B 尝试抓拍，必须返回 409，绝不可接管！
            st_takeover, body_takeover = self._post_json("/api/device/capture", {"flip_seats": False, "client_id": "client-B"})
            self.assertEqual(st_takeover, 409)
            self.assertTrue(body_takeover.get("busy"))

            # B 随后尝试释放（带 B 身份及匿名），均不可释放 A 的摄像头
            for rel_payload in ({"client_id": "client-B"}, {}):
                st_rel, body_rel = self._post_json("/api/device/release", rel_payload)
                self.assertEqual(st_rel, 200)
                self.assertFalse(body_rel.get("released"))
            self.assertEqual(release_calls, 0)

            # A 继续获取第 #3 帧（未受 B 干扰或重置）
            st_3, body_3 = self._post_json("/api/device/capture", {"flip_seats": False, "client_id": "client-A"})
            self.assertEqual(st_3, 200)
            self.assertEqual(body_3["seq"], 3)

            # 3) A 发起第 #4 帧并挂起在途；B 此时抓拍+暂停均立刻返回 409 / released=false
            a_f4 = {}
            t_a4 = threading.Thread(
                target=lambda: a_f4.update({"res": self._post_json("/api/device/capture", {"flip_seats": False, "client_id": "client-A"})})
            )
            t_a4.start()
            self.assertTrue(gate_entered.wait(timeout=2.0))

            t0 = time.monotonic()
            st_b409, _ = self._post_json("/api/device/capture", {"flip_seats": False, "client_id": "client-B"})
            self.assertEqual(st_b409, 409)
            self.assertLess((time.monotonic() - t0) * 1000.0, 250.0)

            st_brel, body_brel = self._post_json("/api/device/release", {"client_id": "client-B"})
            self.assertEqual(st_brel, 200)
            self.assertFalse(body_brel.get("released"))
            self.assertEqual(release_calls, 0)

            # 4) A 在自己第 #4 帧尚未返回前主动暂停发送 release(client-A) -> 等 #4 完成后必须真正释放（不能误报 superseded！）
            a_rel_res = {}
            t_arel = threading.Thread(
                target=lambda: a_rel_res.update({"res": self._post_json("/api/device/release", {"client_id": "client-A"})})
            )
            t_arel.start()
            time.sleep(0.08)
            gate_allow_finish.set()
            t_a4.join(timeout=2.0)
            t_arel.join(timeout=2.0)

            self.assertEqual(a_f4["res"][0], 200)
            self.assertEqual(a_f4["res"][1]["seq"], 4)
            self.assertEqual(a_rel_res["res"][0], 200)
            self.assertTrue(a_rel_res["res"][1].get("released"), f"Owner release failed: {a_rel_res}")
            self.assertEqual(release_calls, 1)
            self.assertEqual(self.ctx.engine._live_seq, 0)

            # 5) 释放后租期清除，新客户端 B 可以正常从 #0001 重新开始，并在同一 HTTP/1.1 长连接上 release -> capture 无 501
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            try:
                conn.request("POST", "/api/device/capture", body='{"flip_seats":false,"client_id":"client-B"}', headers={"Content-Type": "application/json"})
                r1 = conn.getresponse()
                d1 = json.loads(r1.read().decode("utf-8"))
                self.assertEqual(r1.status, 200)
                self.assertEqual(d1["seq"], 1)

                conn.request("POST", "/api/device/release", body='{"client_id":"client-B"}', headers={"Content-Type": "application/json"})
                r2 = conn.getresponse()
                d2 = json.loads(r2.read().decode("utf-8"))
                self.assertEqual(r2.status, 200)
                self.assertTrue(d2.get("released"))

                conn.request("POST", "/api/device/capture", body='{"flip_seats":false,"client_id":"client-B"}', headers={"Content-Type": "application/json"})
                r3 = conn.getresponse()
                d3 = json.loads(r3.read().decode("utf-8"))
                self.assertEqual(r3.status, 200)
                self.assertEqual(d3["seq"], 1)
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

    def test_public_sliding_puzzle_gate_and_static_whitelist(self) -> None:
        """公网防扫九宫格滑块门禁：不泄露目标坐标与原始底图、未对齐换新缺口且 5 次熔断、对齐后会话旋转进入口令登录。"""
        ch = server.CabinAccessGate._generate_slider_challenge()
        self.assertIn("target_left", ch)
        self.assertNotIn("target_left", ch["public"])
        self.assertTrue(ch["public"]["bg_url"].startswith("data:image/webp;base64,"))
        self.assertTrue(ch["public"]["piece_url"].startswith("data:image/webp;base64,"))

        target_permille = round(((ch["target_left"] - ch["start_left"]) / ch["max_travel"]) * 1000.0, 1)
        self.assertFalse(server.CabinAccessGate._verify_slider_payload(ch, ""))
        self.assertFalse(server.CabinAccessGate._verify_slider_payload(ch, f"{target_permille}:10:5"))  # 过快非人工
        self.assertFalse(server.CabinAccessGate._verify_slider_payload(ch, f"{target_permille}:400:0"))  # 无轨迹点
        self.assertFalse(server.CabinAccessGate._verify_slider_payload(ch, "0:400:12"))  # 未对齐
        self.assertTrue(server.CabinAccessGate._verify_slider_payload(ch, f"{target_permille}:420:15"))

        gate = server.CabinAccessGate("team-secret-2026", tls_only=False)
        st, payload, cookie = gate.get_or_create_access("")
        self.assertEqual(st, 200)
        self.assertEqual(payload["stage"], "verify")
        self.assertIn("slider", payload)
        self.assertNotIn("target_left", payload["slider"])
        self.assertIsNotNone(cookie)
        cookie_kv = cookie.split(";", 1)[0]

        # 错误位置返回 403 且自动重随机生成新缺口
        st_bad, bad_payload, _ = gate.step_transition("/api/verify", cookie_kv, "0:350:10")
        self.assertEqual(st_bad, 403)
        self.assertIn("slider", bad_payload)

        # 读取服务端当前会话中的旋转后目标并验证通过后进入 login -> ready
        tok = gate.extract_token(cookie_kv)
        cur_slider = gate._sessions[tok]["slider"]
        ok_permille = round(((cur_slider["target_left"] - cur_slider["start_left"]) / cur_slider["max_travel"]) * 1000.0, 1)
        st_ok, login_payload, login_cookie = gate.step_transition("/api/verify", cookie_kv, f"{ok_permille}:480:18")
        self.assertEqual(st_ok, 200)
        self.assertEqual(login_payload["stage"], "login")
        login_kv = login_cookie.split(";", 1)[0]

        st_ready, ready_payload, ready_cookie = gate.step_transition("/api/login", login_kv, "team-secret-2026")
        self.assertEqual(st_ready, 200)
        self.assertEqual(ready_payload["stage"], "ready")
        self.assertTrue(gate.is_ready(ready_cookie.split(";", 1)[0]))

        # 验证 HTTP 层：未登录时原始未挖洞底图 /xdu-puzzle.webp 与业务 /js/app.js 均返回 401，防止差分比对
        self.ctx.gate = server.CabinAccessGate("team-secret-2026", tls_only=False)
        st_raw_img, _ = self._get_json("/xdu-puzzle.webp")
        self.assertEqual(st_raw_img, 401)
        st_js, _ = self._get_json("/js/app.js")
        self.assertEqual(st_js, 401)


if __name__ == "__main__":
    unittest.main(verbosity=2)
