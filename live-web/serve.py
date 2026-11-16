"""Dashboard served directly by the Raspberry Pi running inference."""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from collections import deque
from urllib.parse import urlparse,parse_qs
import atexit
import json
import os
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parent
DIRECT_PI=True
BIND_HOST=os.environ.get('DMS_WEB_HOST','127.0.0.1')

class LiveController:
    def __init__(self):
        self.lock=threading.RLock()
        self.operations=threading.Lock()
        self.proc=None
        self.frame=None
        self.generation=0
        self.status='stopped'
        self.profile='pose'
        self.source='camera'
        self.error=None
        self.times=deque(maxlen=30)
        self.received=None
        self.cycle=0

    def read(self,proc,generation):
        try:
            for line in proc.stdout:
                msg=json.loads(line)
                with self.lock:
                    if generation!=self.generation: break
                    if msg.get('kind')=='frame':
                        now=time.monotonic()
                        self.times.append(now)
                        self.received=now
                        self.frame=msg
                        self.cycle=msg['cycle']
                        if self.status!='paused': self.status='running'
                    else:
                        self.status=msg.get('status','error')
                        self.cycle=msg.get('cycle',self.cycle)
                        self.error=msg.get('message')
        except (ValueError,OSError) as exc:
            with self.lock:
                if generation==self.generation:
                    self.status='error'
                    self.error=str(exc)
        finally:
            code=proc.wait()
            with self.lock:
                if generation==self.generation:
                    if code and self.status!='error':
                        self.status='error'
                        self.error=f'Inference worker ended ({code}); inspect live-worker.log'
                    elif not code and self.status!='error':
                        self.status='stopped'

    def stop(self):
        with self.lock: proc=self.proc
        if proc and proc.poll() is None:
            try:
                proc.stdin.write('stop\n'); proc.stdin.flush(); proc.stdin.close()
                proc.wait(timeout=7)
            except (OSError,subprocess.TimeoutExpired):
                proc.terminate()
                try: proc.wait(timeout=3)
                except subprocess.TimeoutExpired: proc.kill()
        with self.lock:
            self.status='stopped'
            self.proc=None

    def start(self,profile,source):
        if profile not in ('pose','full'): raise ValueError('Invalid profile')
        if source not in ('video','camera'): raise ValueError('Invalid input source')
        self.stop()
        with self.lock:
            self.generation+=1
            generation=self.generation
            self.status='starting'
            self.profile=profile
            self.source=source
            self.cycle=0
            self.frame=None
            self.received=None
            self.error=None
            self.times.clear()
            cmd=[sys.executable,'-u',str(ROOT.parent/'live-worker.py'),'--profile',profile,'--source',source]
            with (ROOT/'live-worker.log').open('a',encoding='utf-8') as err:
                self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,
                                           text=True,encoding='utf-8',bufsize=1)
            threading.Thread(target=self.read,args=(self.proc,generation),daemon=True).start()

    def control(self,action,profile,source):
        with self.operations:
            if action=='start': self.start(profile,source)
            elif action=='stop': self.stop()
            elif action in ('pause','resume'):
                with self.lock:
                    if not self.proc or self.proc.poll() is not None: raise ValueError('Inference is not running')
                    self.proc.stdin.write(action+'\n'); self.proc.stdin.flush()
                    self.status='paused' if action=='pause' else 'running'
                    if action=='resume': self.times.clear()
            else: raise ValueError('Unknown action')

    def snapshot(self,since):
        with self.lock:
            fps=(len(self.times)-1)/(self.times[-1]-self.times[0]) if len(self.times)>1 else 0
            key=f'{self.generation}:{self.frame["sequence"]}' if self.frame else None
            data={'status':self.status,'profile':self.profile,'source':self.source,'error':self.error,'frame_key':key,
                  'transport':'direct-pi' if DIRECT_PI else 'ssh-relay',
                  'received_fps':fps,'cycle':self.cycle,'frame_age_s':time.monotonic()-self.received if self.received else None}
            if self.frame and since!=key: data['frame']=self.frame
            return data

controller=LiveController()
atexit.register(controller.stop)

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs): super().__init__(*args,directory=str(ROOT),**kwargs)
    def send_json(self,data,status=200):
        payload=json.dumps(data,separators=(',',':')).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        try: self.wfile.write(payload)
        except (BrokenPipeError,ConnectionResetError): pass
    def do_GET(self):
        parsed=urlparse(self.path)
        if parsed.path=='/api/live':
            return self.send_json(controller.snapshot(parse_qs(parsed.query).get('since',[''])[0]))
        return super().do_GET()
    def do_POST(self):
        if self.path!='/api/control': return self.send_error(404)
        origin=self.headers.get('Origin')
        if origin and origin not in ('http://127.0.0.1:8766','http://localhost:8766',f'http://{BIND_HOST}:8766'):
            return self.send_error(403)
        if self.headers.get('Content-Type','').split(';')[0]!='application/json': return self.send_error(415)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if length<1 or length>1024: raise ValueError('Invalid request size')
            body=json.loads(self.rfile.read(length))
            controller.control(body.get('action'),body.get('profile','pose'),body.get('source','video'))
            self.send_json(controller.snapshot(''))
        except (ValueError,OSError,TypeError) as exc:
            self.send_json({'error':str(exc)},400)
    def log_message(self,format,*args):
        if not self.path.startswith('/api/live'): super().log_message(format,*args)

print(f'Live dashboard: http://{BIND_HOST}:8766 (direct_pi={DIRECT_PI})',flush=True)
server=ThreadingHTTPServer((BIND_HOST,8766),Handler)
try: server.serve_forever()
finally: controller.stop(); server.server_close()
