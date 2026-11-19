"""Single authority for local session state, result lifetime and generation checks."""
from collections import deque
import threading
import time
import uuid
from observations import changes, observe

ACTIVE = frozenset(('starting', 'running', 'paused'))
DETECTION_SCENARIOS = ('multiple', 'empty', 'occluded', 'danger')
SCENARIOS = ('idle', 'running', 'busy', 'completed', 'error') + DETECTION_SCENARIOS


class ApiError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class Session:
    def __init__(self, backend, clock=time.monotonic):
        self.backend = backend
        self.clock = clock
        self.lock = threading.RLock()
        self.operations = threading.RLock()
        self.generation = 0
        self.session_id = uuid.uuid4().hex
        self.profile = 'pose'
        self.source = 'camera'
        self._reset()

    def _reset(self):
        self.generation += 1
        self.status = 'stopped'
        self.error = None
        self.frame = None
        self.received = None
        self.cycle = 0
        self.times = deque(maxlen=30)
        self.previous_observations = None
        self.first_received = None
        self.occupied = None

    def _accept(self, message, generation):
        with self.lock:
            if generation != self.generation or self.status not in ACTIVE:
                return
            if message.get('kind') == 'frame':
                self.received = self.clock()
                if self.first_received is None:
                    self.first_received = self.received
                if message.get('cycle', 1) != self.cycle:
                    self.previous_observations = None
                synthetic = self.backend.mode == 'mock'
                fields = observe(message.get('ui_state', {}), self.profile,
                                 synthetic_occlusion=synthetic and message.get('scenario') == 'occluded')
                events = changes(self.previous_observations, fields, frame_id=message['frame_id'],
                                 time_s=round(self.received - self.first_received, 3),
                                 time_basis='session_elapsed', source=self.source, profile=self.profile,
                                 synthetic=synthetic)
                self.frame = dict(message, observations=fields, events=events, observation_version=1)
                self.previous_observations = fields
                self.times.append(self.received)
                self.cycle = message.get('cycle', self.cycle)
                if self.status != 'paused':
                    self.status = 'running'
            else:
                status = message.get('status')
                if status not in ACTIVE | {'stopped', 'completed', 'error'}:
                    status = 'error'
                    message = {'message': '推理进程返回了未知状态'}
                self.status = status
                self.error = message.get('message')
                self.cycle = message.get('cycle', self.cycle)
            if self.status not in ACTIVE:
                self.occupied = None

    def control(self, action, profile='pose', source='video'):
        with self.operations:
            self.backend.tick()
            if action == 'start':
                if profile not in ('pose', 'full') or source not in ('camera', 'video'):
                    raise ApiError('请选择有效的模式和输入来源')
                with self.lock:
                    if self.status in ACTIVE or self.occupied:
                        raise ApiError('设备已被占用，请先停止当前任务；模拟占用可切换到空闲场景释放', 409)
                self.backend.stop()
                with self.lock:
                    self._reset()
                    self.status, self.profile, self.source = 'starting', profile, source
                    self.occupied = {'name': '当前本地会话', 'external': False}
                    generation = self.generation
                try:
                    self.backend.start(profile, source, lambda msg: self._accept(msg, generation))
                except (OSError, ValueError) as exc:
                    self._accept({'status': 'error', 'message': str(exc)}, generation)
                    raise ApiError(str(exc), 503) from exc
            elif action == 'stop':
                if self.occupied and self.occupied.get('external'):
                    raise ApiError('这是其他组员占用的模拟场景，请用场景选择器释放', 409)
                self.backend.stop()
                with self.lock:
                    if self.status != 'error':
                        self.status = 'stopped'
                    self.occupied = None
            elif action in ('pause', 'resume'):
                expected = 'running' if action == 'pause' else 'paused'
                if self.status != expected:
                    raise ApiError('当前状态不能执行此操作', 409)
                self.backend.control(action)
                with self.lock:
                    if self.status in ACTIVE:
                        self.status = 'paused' if action == 'pause' else 'running'
                        if action == 'resume':
                            self.times.clear()
            elif action == 'delete_result':
                if self.backend.mode != 'mock':
                    raise ApiError('真实模式不支持删除；此入口仅清除模拟结果', 403)
                if self.status in ACTIVE or self.occupied:
                    raise ApiError('请先停止当前任务再删除模拟结果', 409)
                self.backend.stop()
                with self.lock:
                    self._reset()
            else:
                raise ApiError('未知操作')

    def scenario(self, name):
        if self.backend.mode != 'mock':
            raise ApiError('真实模式未启用模拟接口', 403)
        if name not in SCENARIOS:
            raise ApiError('未知模拟场景')
        with self.operations:
            self.backend.stop()
            with self.lock:
                self._reset()
                if name == 'busy':
                    self.status = 'occupied'
                    self.occupied = {'name': '模拟组员 · 小李', 'external': True}
                elif name != 'idle':
                    self.status = 'starting'
                    self.occupied = {'name': '当前本地会话', 'external': False}
                    generation = self.generation
                    self.backend.load_scenario(name, self.profile, self.source,
                                               lambda msg: self._accept(msg, generation))

    def snapshot(self, since=''):
        with self.operations:
            self.backend.tick()
            with self.lock:
                duration = self.times[-1] - self.times[0] if len(self.times) > 1 else 0
                key = f'{self.session_id}:{self.generation}:{self.frame["sequence"]}' if self.frame else None
                data = {
                    'api_version': 1, 'mode': self.backend.mode, 'generation': self.generation,
                    'session_id': self.session_id,
                    'status': self.status, 'profile': self.profile, 'source': self.source,
                    'error': self.error, 'occupied': self.occupied, 'has_result': self.frame is not None,
                    'capabilities': {'scenarios': self.backend.mode == 'mock',
                                     'delete_result': self.backend.mode == 'mock'},
                    'transport': 'mock' if self.backend.mode == 'mock' else 'direct-pi',
                    'received_fps': (len(self.times)-1)/duration if duration else 0,
                    'cycle': self.cycle, 'frame_key': key,
                    'frame_age_s': self.clock()-self.received if self.received is not None else None,
                }
                if self.frame and since != key:
                    data['frame'] = self.frame
                return data

    def close(self):
        with self.operations:
            self.backend.stop()
