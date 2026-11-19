"""Opt-in OFFLINE Pi experiment. Stop all live inference first; never deploy these flags."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference_device import reserve_offline_device

VARIANTS = {'baseline': (1, 1, False), 'det3': (3, 1, False),
            'belt3': (1, 3, False), 'schedule3': (3, 3, False),
            'tiny': (1, 1, True), 'tiny_schedule3': (3, 3, True)}

def thermal():
    return {'temperature_c': int(Path('/sys/class/thermal/thermal_zone0/temp').read_text())/1000,
            'frequency_khz': int(Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq').read_text()),
            'throttled': subprocess.check_output(['vcgencmd', 'get_throttled'], text=True).strip()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tiny', type=Path, default=ROOT/'data/local/tiny/end2end.onnx')
    parser.add_argument('--frames', type=int, default=225)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--threads', type=int, choices=(1,2,3,4), default=2)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--no-roi', action='store_true')
    a = parser.parse_args()
    if a.frames < 10 or a.repeats < 1: parser.error('Use at least 10 frames and one repeat')
    with reserve_offline_device() as device_fd:
        run(a, device_fd)


def run(a, device_fd):
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT/'config/pose.json').read_text())
    template = [s.replace('{ROOT}',str(ROOT)) for s in config['args']]
    def setarg(args, key, value): args[args.index(key)+1] = str(value)
    report = {'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(), 'frames':a.frames,
              'warmup_frames_excluded':5,'repeats':a.repeats,'threads':a.threads,'web_active':False,
              'scope':'offline full C++ pipeline; visualization and output IO included only in wall time',
              'input_note':'unlabelled input; comparisons are agreement with baseline, not accuracy',
              'tiny_sha256':hashlib.sha256(a.tiny.read_bytes()).hexdigest() if a.tiny.exists() else None,
              'runs':[]}
    for repeat in range(a.repeats):
        order=a.variants[repeat:]+a.variants[:repeat]
        for name in order:
            det,belt,tiny=VARIANTS[name]
            folder=out/f'{name}-r{repeat+1}'
            folder.mkdir()
            args=template.copy()
            i=args.index('--save-video');del args[i:i+2]
            setarg(args,'--video',a.input.resolve());setarg(args,'--max-frames',a.frames)
            setarg(args,'--ui-state-file',folder/'ui_state.json')
            if a.no_roi:setarg(args,'--front-seat-roi-file',folder/'unconfigured-roi.txt')
            if tiny: args[3]=str(a.tiny.resolve())
            env={**os.environ,**{k:v.replace('{ROOT}',str(ROOT)) for k,v in config['env_overrides'].items()}}
            for key in ('DMS_LIVE_PACKET', 'DMS_LIVE_VIDEO_LATEST', 'DMS_BATCH_UI_JSONL'):
                env.pop(key, None)
            env.update(DMS_EXPERIMENT_TRACE=str(folder/'trace.jsonl'), DMS_EXPERIMENT_DET_INTERVAL=str(det),
                       DMS_EXPERIMENT_BELT_INTERVAL=str(belt),DMS_ORT_THREADS=str(a.threads),DMS_ORT_SPIN='0',DMS_LOG_LEVEL='3')
            before=thermal();started=time.perf_counter()
            with (folder/'run.log').open('w') as log:
                subprocess.run(args,env=env,cwd=folder,stdout=log,stderr=subprocess.STDOUT,
                               pass_fds=(device_fd,),check=True,timeout=180)
            wall=time.perf_counter()-started
            rows=[json.loads(s) for s in (folder/'trace.jsonl').read_text().splitlines()]
            if [r['frame'] for r in rows] != list(range(a.frames)):
                raise ValueError('Dropped or failed frames')
            values=[r['ms'] for r in rows[5:]]
            row={'variant':name,'repeat':repeat+1,'mean_ms':statistics.mean(values),
                 'p95_ms':sorted(values)[min(len(values)-1,int(.95*len(values)))],
                 'core_fps':1000/statistics.mean(values),'wall_s':wall,'wall_fps':a.frames/wall,
                 'fresh_detection_frames':sum(r['detector_fresh'] for r in rows),
                 'before':before,'after':thermal()}
            report['runs'].append(row)
            (out/'summary.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(row),flush=True)

if __name__ == '__main__':
    try:
        main()
    except RuntimeError as exc:
        sys.exit(str(exc))
