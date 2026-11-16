"""Keep real subprocess, stdin control and reader cleanup; use a tiny producer instead of AI."""
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'live-web'))
from backends import ProcessBackend


class ProcessTests(unittest.TestCase):
    def run_worker(self, source):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        worker = Path(folder.name) / 'worker.py'
        worker.write_text(source, encoding='utf-8')
        backend = ProcessBackend(worker)
        self.addCleanup(backend.stop)
        return backend

    def test_actual_pipe_pause_resume_stop_and_cleanup(self):
        backend = self.run_worker('''import json,sys
print(json.dumps({'kind':'frame','sequence':1,'frame_id':0,'cycle':1,'ui_state':{'frame_id':0}}),flush=True)
for line in sys.stdin:
 action=line.strip()
 if action=='stop':break
 print(json.dumps({'kind':'status','status':'paused' if action=='pause' else 'running'}),flush=True)
''')
        events = {status: threading.Event() for status in ('frame', 'paused', 'running', 'stopped')}
        def receive(message):
            events[message.get('status', 'frame')].set()
        backend.start('pose', 'video', receive)
        self.assertTrue(events['frame'].wait(5))
        backend.control('pause')
        self.assertTrue(events['paused'].wait(5))
        backend.control('resume')
        self.assertTrue(events['running'].wait(5))
        proc, reader = backend.proc, backend.reader
        backend.stop()
        self.assertTrue(events['stopped'].is_set())
        self.assertEqual(proc.poll(), 0)
        self.assertFalse(reader.is_alive())

    def test_worker_error_preserves_cause_after_exit(self):
        backend = self.run_worker("import json,sys\nprint(json.dumps({'status':'error','message':'camera missing'}),flush=True)\nsys.exit(1)\n")
        done, messages = threading.Event(), []
        def receive(message):
            messages.append(message)
            done.set()
        backend.start('pose', 'camera', receive)
        self.assertTrue(done.wait(5))
        self.assertEqual(messages[-1]['message'], 'camera missing')
        self.assertIsNotNone(backend.proc.poll())

    def test_malformed_output_ends_producer(self):
        backend = self.run_worker("import time\nprint('not json',flush=True)\ntime.sleep(60)\n")
        done, messages = threading.Event(), []
        backend.start('pose', 'video', lambda msg: (messages.append(msg), done.set()))
        self.assertTrue(done.wait(5))
        self.assertEqual(messages[-1]['status'], 'error')
        self.assertIsNotNone(backend.proc.poll())


if __name__ == '__main__':
    unittest.main()
