#!/usr/bin/env python3
"""Run C++ inference on a video or USB camera and stream same-frame results."""
import argparse
import base64
import json
import os
import re
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import threading
from inference_device import reserve_device

p=argparse.ArgumentParser()
p.add_argument('--profile',choices=['pose','full'],default='pose')
p.add_argument('--source',choices=['video','camera'],default='video')
p.add_argument('--camera-device',default=os.environ.get('DMS_CAMERA_DEVICE','/dev/video0'))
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
config_path=base/'config'/f'{a.profile}.json'
if not config_path.exists():
    config_path=base/'results'/f'cabin-{a.profile}-final/command.json'
config=json.loads(config_path.read_text())
args=[value.replace('{ROOT}',str(base)) for value in config['args']]
def set_arg(flag,value):
    if flag in args: args[args.index(flag)+1]=str(value)
    else: args.extend([flag,str(value)])
def remove_arg(flag):
    if flag in args:
        i=args.index(flag)
        del args[i:i+2]
if '--save-video' in args:
    i=args.index('--save-video')
    del args[i:i+2]
if a.source=='camera':
    device=Path(a.camera_device).resolve()
    match=re.fullmatch(r'/dev/video(\d+)',str(device))
    if not match or not device.exists():
        emit({'kind':'status','status':'error','message':'USB 摄像头未连接，请检查设备和 USB 接口'})
        raise SystemExit(1)
    remove_arg('--video')
    set_arg('--camera',match.group(1))
    set_arg('--camera-fps','30')
    # Calibration for the sample video does not apply to this new camera.
    set_arg('--front-seat-roi-file',base/'config/camera-unconfigured-roi.txt')
    remove_arg('--camera-param-file')
    remove_arg('--camera-param-profile')
else:
    set_arg('--video',base/'validation-inputs/cabin-full-225.mkv')
remove_arg('--max-frames')
# Omitting --max-frames uses the program's unlimited default.
env=dict(os.environ,**{key:value.replace('{ROOT}',str(base)) for key,value in config['env_overrides'].items()})
env.update(DMS_ORT_THREADS='2',DMS_ORT_SPIN='0',DMS_LOG_LEVEL='1')
sequence=0
cycle=0
failed=False
reservation = reserve_device()
try:
    device_fd = reservation.__enter__()
except (RuntimeError, OSError) as exc:
    emit({'kind':'status','status':'error','message':str(exc)})
    raise SystemExit(1)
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
            emit({'kind':'status','status':'starting','cycle':cycle,'profile':a.profile,'source':a.source})
            with (base/'results'/f'live-{a.profile}.log').open('w') as log:
                with process_lock:
                    process=subprocess.Popen(args,cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,
                                             pass_fds=(device_fd,))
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
                            emit(dict(meta,kind='frame',sequence=sequence,cycle=cycle,profile=a.profile,source=a.source,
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
                if a.source=='camera' and not stop.is_set():
                    failed=True
                    emit({'kind':'status','status':'error','message':'摄像头采集已结束，请检查连接后重新开始'})
                    break
finally:
    with process_lock:
        if process and process.poll() is None:
            process.send_signal(signal.SIGCONT)
            process.terminate()
            try: process.wait(timeout=4)
            except subprocess.TimeoutExpired: process.kill(); process.wait()
    if not failed: emit({'kind':'status','status':'stopped'})
    reservation.__exit__(None, None, None)
