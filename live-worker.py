#!/usr/bin/env python3
"""Pi worker: run C++ inference and stream atomic frame packets over SSH."""
import argparse
import base64
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import threading

p=argparse.ArgumentParser()
p.add_argument('--profile',choices=['pose','full'],default='pose')
a=p.parse_args()
base=Path(__file__).resolve().parent
stop=threading.Event()
paused=threading.Event()
process_lock=threading.Lock()
output_lock=threading.Lock()
process=None

def emit(message):
    with output_lock:
        try: print(json.dumps(message,separators=(',',':')),flush=True)
        except (BrokenPipeError,OSError): stop.set()

def control():
    try:
        for line in sys.stdin:
            action=line.strip()
            with process_lock:
                if action=='pause':
                    paused.set()
                    if process and process.poll() is None: process.send_signal(signal.SIGSTOP)
                    emit({'kind':'status','status':'paused'})
                elif action=='resume':
                    paused.clear()
                    if process and process.poll() is None: process.send_signal(signal.SIGCONT)
                    emit({'kind':'status','status':'running'})
                elif action=='stop':
                    stop.set()
                    break
    finally: stop.set()

threading.Thread(target=control,daemon=True).start()
for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
    signal.signal(sig,lambda *_:stop.set())
(base/'results').mkdir(exist_ok=True)
config=json.loads((base/'config'/f'{a.profile}.json').read_text())
args=[value.replace('{ROOT}',str(base)) for value in config['args']]
def set_arg(flag,value): args[args.index(flag)+1]=str(value)
if '--save-video' in args:
    i=args.index('--save-video')
    del args[i:i+2]
set_arg('--video',base/'validation-inputs/cabin-full-225.mkv')
i=args.index('--max-frames')
del args[i:i+2]  # Omitting this option uses the program's unlimited default.
env=dict(os.environ,**{key:value.replace('{ROOT}',str(base)) for key,value in config['env_overrides'].items()})
env.update(DMS_ORT_THREADS='2',DMS_ORT_SPIN='0',DMS_LOG_LEVEL='1')
sequence=0
cycle=0
failed=False
try:
    with tempfile.TemporaryDirectory(prefix='dms-live-piadmin-',dir='/dev/shm') as folder:
        folder=Path(folder)
        packet=folder/'packet.bin'
        env['DMS_LIVE_PACKET']=str(packet)
        set_arg('--ui-state-file',folder/'ui_state.json')
        while not stop.is_set():
            while paused.is_set() and not stop.wait(0.05): pass
            if stop.is_set(): break
            cycle+=1
            packet.unlink(missing_ok=True)
            emit({'kind':'status','status':'starting','cycle':cycle,'profile':a.profile})
            with (base/'results'/f'live-{a.profile}.log').open('w') as log:
                with process_lock:
                    process=subprocess.Popen(args,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT)
                    if paused.is_set(): process.send_signal(signal.SIGSTOP)
                last_frame=-1
                while not stop.is_set():
                    ended=process.poll() is not None
                    if paused.is_set():
                        if ended: break
                        stop.wait(0.03)
                        continue
                    try:
                        payload=packet.read_bytes()
                        size=struct.unpack('<I',payload[:4])[0]
                        if size>100000 or len(payload)<4+size+4: raise ValueError('Invalid frame packet')
                        meta=json.loads(payload[4:4+size])
                        if meta['frame_id']!=last_frame:
                            last_frame=meta['frame_id']
                            assert meta['ui_state']['frame_id']==last_frame
                            sequence+=1
                            emit(dict(meta,kind='frame',sequence=sequence,cycle=cycle,profile=a.profile,
                                      jpeg=base64.b64encode(payload[4+size:]).decode('ascii')))
                    except FileNotFoundError: pass
                    if ended: break
                    stop.wait(0.01)
                with process_lock:
                    if process.poll() is None:
                        process.send_signal(signal.SIGCONT)
                        process.terminate()
                        try: process.wait(timeout=4)
                        except subprocess.TimeoutExpired: process.kill(); process.wait()
                if process.returncode and not stop.is_set():
                    failed=True
                    emit({'kind':'status','status':'error','message':f'Inference exited with code {process.returncode}'})
                    break
finally:
    with process_lock:
        if process and process.poll() is None:
            process.send_signal(signal.SIGCONT)
            process.terminate()
            try: process.wait(timeout=4)
            except subprocess.TimeoutExpired: process.kill(); process.wait()
    if not failed: emit({'kind':'status','status':'stopped'})
