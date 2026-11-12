#!/usr/bin/env python3
"""Crop the supplied annotated example for the live and benchmark pipelines."""
import hashlib
import json
from pathlib import Path
import subprocess

base = Path(__file__).resolve().parent
source = base / 'samples/cabin-annotated-source.mp4'
output = base / 'validation-inputs'
output.mkdir(exist_ok=True)
for name, limit in [('cabin-full-225.mkv', []), ('cabin-annotated.mkv', ['-frames:v', '180'])]:
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(source), '-vf', 'crop=640:480:0:0',
                    *limit, '-an', '-c:v', 'ffv1', '-y', str(output / name)], check=True)
(output / 'provenance.json').write_text(json.dumps({
    'source': 'samples/cabin-annotated-source.mp4',
    'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'transform': 'Crop left 640x480 camera area; FFV1 lossless output; 225/full and 180-frame inputs',
    'limitation': 'Existing detection boxes remain. Not raw camera footage or an accuracy dataset.'
}, indent=2), encoding='utf-8')
print('Prepared video inputs in', output)
