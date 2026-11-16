"""Exercise real session/HTTP behavior; replace only the frame producer/clock."""
import concurrent.futures
import json
from pathlib import Path
import sys
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'live-web'))
from backends import MockBackend, ProcessBackend
from serve import make_server
from session import ApiError, Session


class Clock:
    value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.backend = MockBackend(self.clock)
        self.session = Session(self.backend, self.clock)
        self.addCleanup(self.session.close)

    def test_full_lifecycle_pause_complete_delete_and_restart(self):
        s = self.session
        s.control('start', 'full', 'video')
        self.assertEqual(s.snapshot()['status'], 'starting')
        self.clock.advance(1)
        frame = s.snapshot()
        self.assertEqual(frame['status'], 'running')
        self.assertEqual(frame['frame']['frame_id'], frame['frame']['ui_state']['frame_id'])
        self.assertNotIn('frame', s.snapshot(frame['frame_key']))
        with self.assertRaises(ApiError) as raised:
            s.control('delete_result')
        self.assertEqual(raised.exception.status, 409)
        s.control('pause')
        self.clock.advance(100)
        self.assertEqual(s.snapshot()['frame_key'], frame['frame_key'])
        self.assertEqual(s.snapshot()['status'], 'paused')
        s.control('resume')
        self.clock.advance(8)
        complete = s.snapshot()
        self.assertEqual(complete['status'], 'completed')
        self.assertIsNone(complete['occupied'])
        self.assertEqual(complete['frame']['frame_id'], 79)
        s.control('delete_result')
        self.assertFalse(s.snapshot()['has_result'])
        self.assertIsNone(s.snapshot()['frame_key'])
        self.assertNotIn('frame', s.snapshot())
        s.control('delete_result')  # Retry is safe and remains empty.
        s.control('start')
        self.assertGreater(s.snapshot()['generation'], complete['generation'])

    def test_all_scenarios_conflict_error_and_recovery(self):
        s = self.session
        s.scenario('busy')
        self.assertTrue(s.snapshot()['occupied']['external'])
        for action in ('start', 'stop', 'delete_result'):
            with self.assertRaises(ApiError) as raised:
                s.control(action)
            self.assertEqual(raised.exception.status, 409)
        s.scenario('running')
        self.assertEqual(s.snapshot()['status'], 'running')
        s.control('stop')
        self.assertEqual(s.snapshot()['status'], 'stopped')
        s.scenario('error')
        original = s.snapshot()['error']
        s.control('stop')
        self.assertEqual(s.snapshot()['error'], original)
        s.scenario('completed')
        self.assertTrue(s.snapshot()['has_result'])
        s.scenario('idle')
        self.assertFalse(s.snapshot()['has_result'])
        self.assertIsNone(s.snapshot()['error'])

    def test_stale_producer_cannot_restore_deleted_or_new_result(self):
        s = self.session
        s.control('start')
        old_emit = self.backend.emit
        self.clock.advance(1)
        old_frame = s.snapshot()['frame']
        s.control('stop')
        s.control('delete_result')
        old_emit(old_frame)
        self.assertFalse(s.snapshot()['has_result'])
        s.control('start')
        old_emit(old_frame)
        self.assertEqual(s.snapshot()['status'], 'starting')
        self.assertFalse(s.snapshot()['has_result'])

    def test_two_simultaneous_starts_have_one_winner(self):
        gate = threading.Barrier(2)
        def start():
            gate.wait()
            try:
                self.session.control('start')
                return 200
            except ApiError as exc:
                return exc.status
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: start(), range(2)))
        self.assertEqual(sorted(results), [200, 409])

    def test_real_mode_rejects_mock_without_starting_process(self):
        backend = ProcessBackend()
        s = Session(backend)
        for operation in (lambda: s.scenario('completed'), lambda: s.control('delete_result')):
            with self.assertRaises(ApiError) as raised:
                operation()
            self.assertEqual(raised.exception.status, 403)
        self.assertIsNone(backend.proc)
        self.assertFalse(s.snapshot()['capabilities']['scenarios'])

    def test_invalid_inputs_do_not_reset_current_result(self):
        s = self.session
        s.scenario('completed')
        generation = s.generation
        for operation in (lambda: s.scenario('no-such-state'), lambda: s.control('start', 'bad'),
                          lambda: s.control('resume'), lambda: s.control('unknown')):
            with self.assertRaises(ApiError):
                operation()
        self.assertEqual(s.generation, generation)
        self.assertTrue(s.snapshot()['has_result'])

    def test_restart_cannot_reuse_old_frame_key(self):
        self.session.scenario('completed')
        old = self.session.snapshot()
        restarted = Session(MockBackend(self.clock), self.clock)
        restarted.scenario('completed')
        fresh = restarted.snapshot(old['frame_key'])
        self.assertNotEqual(fresh['session_id'], old['session_id'])
        self.assertIn('frame', fresh)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.session = Session(MockBackend(self.clock), self.clock)
        self.server, _ = make_server(port=0, session=self.session)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        self.session.close()

    def request(self, path, data=None, headers=None):
        hdr = {'Content-Type': 'application/json', **(headers or {})}
        req = Request(self.base+path, data=json.dumps(data).encode() if data is not None else None, headers=hdr)
        try:
            response = urlopen(req, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            body = response.read()
            return response.status, body

    def test_page_assets_actual_http_and_deletion(self):
        for path in ('/', '/assets/controller.js', '/assets/display.js', '/assets/dashboard.css', '/fixtures/cabin.svg'):
            self.assertEqual(self.request(path)[0], 200)
        code, body = self.request('/api/mock', {'scenario': 'completed'})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)['api_version'], 1)
        code, body = self.request('/api/control', {'action': 'delete_result'})
        self.assertEqual(code, 200)
        self.assertFalse(json.loads(body)['has_result'])
        self.assertNotIn('frame', json.loads(self.request('/api/live')[1]))

    def test_http_conflicts_validation_and_static_isolation(self):
        self.request('/api/mock', {'scenario': 'busy'})
        self.assertEqual(self.request('/api/control', {'action': 'start'})[0], 409)
        self.assertEqual(self.request('/api/control', [1, 2])[0], 400)
        self.assertEqual(self.request('/api/control', {'action': 'stop'}, {'Origin': 'https://other.example'})[0], 403)
        self.assertEqual(self.request('/api/live', headers={'Host': 'untrusted.example'})[0], 403)
        for path in ('/serve.py', '/worker.log', '/fixtures/frame.json', '/assets/', '/../README.md'):
            self.assertEqual(self.request(path)[0], 404)


if __name__ == '__main__':
    unittest.main()
