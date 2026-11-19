#!/usr/bin/env python3
"""Run the supplied models on Pi CPU; write logs, timing, and visualization."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import shutil
import statistics
import subprocess
import time
from inference_device import reserve_device

p = argparse.ArgumentParser()
p.add_argument('--profile', choices=['full', 'pose'], default='full')
p.add_argument('--input', default='../validation-inputs/cabin-annotated.mkv')
p.add_argument('--image', action='store_true')
p.add_argument('--camera', type=int, help='Use a connected V4L2 camera index instead of a file')
p.add_argument('--frames', type=int, default=60)
p.add_argument('--tag', default='full-baseline')
p.add_argument('--save-video', action='store_true')
p.add_argument('--no-roi', action='store_true')
p.add_argument('--display', action='store_true')
a = p.parse_args()
if a.image and a.camera is not None:
    p.error('--image and --camera are mutually exclusive')
base = Path(__file__).resolve().parent
src = base / 'greey0417'
out = base / 'results' / a.tag
binary = base / 'build_pi_release/pipeline/person_pipeline_app'
args = [str(binary),
        str(src/'models/FastestDet/babyseat-ap05-0.6751-352x352.onnx'),
        str(src/'models/mobilenetv3/belt/mobilenetv3_large_model_exclude_belt2_leftheyellow.onnx'),
        str(src/'models/rtmpose/rtmpose-s/end2end.onnx'),
        '--camera' if a.camera is not None else ('--image' if a.image else '--video'),
        str(a.camera) if a.camera is not None else str(src/a.input),
        '--det-labels', str(src/'modules/FastestDet/label.txt'),
        '--belt-labels', str(src/'modules/mobilenetv3/label.txt'),
        '--ui-state-file', str(out/'ui_state.json'),
        '--front-seat-roi-file', str(out/'unconfigured-roi.txt' if a.no_roi else src/'front_seat_roi.txt'),
        '--bodytype-model', str(src/'models/bodytype/bodytype_cluster_model.yml'),
        '--cls-crop-expand-ratio', '0', '--age-gender-crop-expand-ratio', '0']
if not a.display:
    args += ['--no-display']
if not a.image and a.frames > 0:
    args += ['--max-frames', str(a.frames)]
if a.save_video and not a.image:
    args += ['--save-video', str(out/'visualization.mp4')]
if a.profile == 'full':
    for key, rel in [
        ('babyseat-dir-model', 'models/mobilenetv3/babyseat-direction/best_mobilenetv3_small_model_babyseat_2class.onnx'),
        ('babyseat-dir-labels', 'models/mobilenetv3/babyseat-direction/2_classes.txt'),
        ('age-model', 'models/age-gender-split/best_mobilenetv3_small_age_only_raw_4source_8_2_c2_40000_ordinal_gray3_ordinal.onnx'),
        ('gender-model', 'models/age-gender-split/mobilenetv3_small_100_0324_gender_split_dataset_gray_3source_0325_random.onnx'),
        ('mono-model', 'models/lite-mono/lite_mono_full_2.5m.onnx'),
        ('mono-calib', 'modules/lite-mono/auto_calib.yaml'),
        ('face-model', 'models/Face-Detector-1MB-master/version-slim-320_simplified.onnx'),
        ('camera-param-file', 'cam_param.txt')]:
        args += ['--'+key, str(src/rel)]
    args += ['--age-thr', '0.5', '--gender-thr', '0.7', '--age-labels', '0-6,8-16,18-100',
             '--gender-labels', 'female,male', '--camera-param-profile', 'ir']
env = dict(os.environ, DMS_LOG_LEVEL='3')
env['LD_LIBRARY_PATH'] = str(src/'third_party/onnxruntime-linux-aarch64-1.18.1/lib')+':'+env.get('LD_LIBRARY_PATH','')

def thermal():
    r = {}
    for k, f in [('temp_c','/sys/class/thermal/thermal_zone0/temp'),('freq_khz','/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq')]:
        try: r[k] = int(Path(f).read_text()) / (1000 if k=='temp_c' else 1)
        except (OSError, ValueError): pass
    if shutil.which('vcgencmd'):
        result = subprocess.run(['vcgencmd','get_throttled'],text=True,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        r['throttled'] = result.stdout.strip() if result.returncode == 0 else 'unavailable to current user'
    return r

with reserve_device() as device_fd:
    out.mkdir(parents=True, exist_ok=True)
    (out/'command.json').write_text(json.dumps({'args':args,'env_overrides':{k:env[k] for k in ['DMS_LOG_LEVEL','LD_LIBRARY_PATH','DMS_ORT_THREADS','DMS_ORT_SPIN'] if k in env},'profile':a.profile},indent=2))
    before = thermal()
    start = time.monotonic()
    with (out/'inference.log').open('w') as f:
        proc = subprocess.Popen(args, cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT,
                                pass_fds=(device_fd,))
        samples=[]
        while proc.poll() is None:
            sample=thermal()
            sample['elapsed_s']=time.monotonic()-start
            try:
                status=Path('/proc/%d/status'%proc.pid).read_text()
                sample['rss_kib']=int(re.search(r'VmRSS:\s+(\d+)',status)[1])
                sample['threads']=int(re.search(r'Threads:\s+(\d+)',status)[1])
            except (OSError,TypeError): pass
            samples.append(sample)
            time.sleep(0.5)
    wall=time.monotonic()-start
    usage=resource.getrusage(resource.RUSAGE_CHILDREN)
    log=(out/'inference.log').read_text(errors='replace')
    rows=[(float(x),int(n)) for x,n in re.findall(r'\[pipeline onnx\] frame total = ([\d.]+) ms\s+persons=(\d+)',log)]
    steady=[x for x,n in rows[5:]] if len(rows)>5 else [x for x,n in rows]
    report={'exit_code':proc.returncode,'profile':a.profile,'input':('camera:'+str(a.camera)) if a.camera is not None else str(src/a.input),'input_note':'Live camera; calibration must match this camera' if a.camera is not None else ('Image; bundled calibration may not match this scene' if a.image else 'Previously annotated bundled video (or cropped camera area); not an independent accuracy set'),
            'frames_measured':len(rows),'warmup_frames_excluded':5 if len(rows)>5 else 0,
            'process_wall_s':wall,'process_cpu_s':usage.ru_utime+usage.ru_stime,'max_rss_kib':usage.ru_maxrss,
            'thermal_before':before,'thermal_after':thermal(),'samples':samples,'frame_ms':[x for x,n in rows], 'persons_per_frame':[n for x,n in rows]}
    if steady:
        report.update(mean_pipeline_ms=statistics.mean(steady),median_pipeline_ms=statistics.median(steady),
                      p95_pipeline_ms=sorted(steady)[min(len(steady)-1,int(len(steady)*0.95))],
                      pipeline_fps=1000/statistics.mean(steady))
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['samples','frame_ms','persons_per_frame']},indent=2),flush=True)
    if proc.returncode:
        print(log[-3500:],flush=True)
    raise SystemExit(proc.returncode)
