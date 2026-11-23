"""Frame producers. Only ProcessBackend may launch inference or touch hardware."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from session import DETECTION_SCENARIOS

ROOT = Path(__file__).resolve().parents[1]


class ProcessBackend:
    mode = 'pi'

    def __init__(self, worker_path=None):
        self.worker_path = Path(worker_path) if worker_path is not None else ROOT / 'live-worker.py'
        self.proc = None
        self.reader = None

    def start(self, profile, source, emit):
        folder = ROOT / 'results' / 'live-web'
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', str(self.worker_path),
                   '--profile', profile, '--source', source]
        with (folder / 'worker.log').open('a', encoding='utf-8') as log:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=log, text=True, encoding='utf-8', bufsize=1)
        self.reader = threading.Thread(target=self._read, args=(self.proc, emit), daemon=True)
        self.reader.start()

    @staticmethod
    def _read(proc, emit):
        terminal = None
        try:
            for line in proc.stdout:
                message = json.loads(line)
                if not isinstance(message, dict):
                    raise ValueError('推理进程输出格式错误')
                if message.get('status') in ('stopped', 'completed', 'error'):
                    terminal = message
                else:
                    emit(message)
        except (ValueError, OSError) as exc:
            terminal = {'status': 'error', 'message': str(exc)}
            if proc.poll() is None:
                proc.terminate()
        finally:
            proc.stdout.close()
            code = proc.wait()
            if code and (not terminal or terminal.get('status') != 'error'):
                terminal = {'status': 'error', 'message': f'推理进程退出 ({code})，请查看 results/live-web/worker.log'}
            emit(terminal or {'status': 'stopped'})

    def control(self, action):
        if not self.proc or self.proc.poll() is not None:
            raise ValueError('推理进程已退出，请重新开始')
        self.proc.stdin.write(action + '\n')
        self.proc.stdin.flush()

    def stop(self):
        proc = self.proc
        if proc and proc.poll() is None:
            try:
                self.control('stop')
                proc.stdin.close()
                proc.wait(timeout=7)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if self.reader:
            self.reader.join(timeout=2)
        if proc and proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        self.proc = self.reader = None

    def tick(self):
        pass


class MockBackend:
    mode = 'mock'

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.fixture = json.loads((ROOT / 'live-web/fixtures/frame.json').read_text(encoding='utf-8'))
        self.emit = None
        self.paused = False
        self.elapsed = 0
        self.last = clock()
        self.last_frame = -1

    def start(self, profile, source, emit):
        self.profile, self.source, self.emit = profile, source, emit
        self.elapsed, self.last, self.last_frame = 0, self.clock(), -1
        self.sequence = 0
        self.paused, self.auto_complete = False, True
        self.scenario_name = None

    def _frame(self, index):
        self.last_frame = index
        frame = copy.deepcopy(self.fixture)
        self.sequence += 1
        frame.update(kind='frame', sequence=self.sequence, frame_id=index,
                     profile=self.profile, source=self.source, cycle=1)
        frame['ui_state']['frame_id'] = index
        ui = frame['ui_state']
        name = self.scenario_name
        if name in DETECTION_SCENARIOS:
            frame['scenario'] = name
            frame['preview_url'] = '/fixtures/detection.svg#' + name
            ui.update(target_count={'empty': 0, 'multiple': 3}.get(name, 1),
                      driver_present=name == 'multiple', codriver_present=name != 'empty',
                      rear_passenger_count=int(name == 'multiple'),
                      codriver_abnormal=name == 'danger',
                      codriver_abnormal_type='foot_on_dashboard' if name == 'danger' else None,
                      codriver_belt_status='unknown' if name in ('empty', 'occluded') else 'unfastened')
        for seat in ('driver', 'codriver'):
            if not ui[seat + '_present']:
                ui[seat + '_belt_status'] = 'unknown'
            if not ui[seat + '_present'] or self.profile == 'pose':
                for key in ('age', 'gender', 'bodytype_label'):
                    ui[seat + '_' + key] = 'unknown'
                for key in ('height_mm', 'height_conf', 'height_src', 'bodytype_conf', 'bodytype_src'):
                    ui[seat + '_' + key] = None
                ui[seat + '_bodytype_features'] = 0
        self.emit(frame)

    def tick(self):
        current = self.clock()
        delta, self.last = max(0, current-self.last), current
        if not self.emit or self.paused:
            return
        self.elapsed += delta
        if self.elapsed < 0.6:
            return
        index = min(79, int((self.elapsed-0.6)*10))
        if index != self.last_frame:
            self.last_frame = index
            self._frame(index)
        if self.auto_complete and self.elapsed >= 8.6:
            self.emit({'status': 'completed'})
            self.emit = None
        elif not self.auto_complete and index == 79:
            self.elapsed, self.last_frame = 0.6, -1

    def control(self, action):
        self.tick()
        self.paused = action == 'pause'

    def stop(self):
        self.emit = None

    def load_scenario(self, name, profile, source, emit):
        self.start(profile, source, emit)
        self.scenario_name = name
        self._frame(79 if name == 'completed' else 0)
        if name == 'running' or name in DETECTION_SCENARIOS:
            self.elapsed, self.auto_complete = 0.6, False
        else:
            emit({'status': name, 'message': '模拟异常：摄像头断开。切换空闲后可重新开始。' if name == 'error' else None})
            self.emit = None
