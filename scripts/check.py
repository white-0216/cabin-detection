"""Portable, offline acceptance entrypoint. No Pi, model execution or third-party Python packages."""
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def main():
    for file in [ROOT/'live-worker.py', *list((ROOT/'live-web').glob('*.py')),
                 *list((ROOT/'scripts').glob('*.py')), *list((ROOT/'tests').glob('*.py'))]:
        ast.parse(file.read_text(encoding='utf-8'), filename=str(file))
    for item in json.loads((ROOT/'assets-manifest.json').read_text(encoding='utf-8')):
        content = (ROOT/item['path']).read_bytes()
        assert len(content) == item['bytes'] and hashlib.sha256(content).hexdigest() == item['sha256'], item['path']
    fixture = json.loads((ROOT/'live-web/fixtures/frame.json').read_text(encoding='utf-8'))
    assert fixture['synthetic'] is True and fixture['frame_id'] == fixture['ui_state']['frame_id']
    ET.parse(ROOT/'live-web/fixtures/cabin.svg')
    html = (ROOT/'live-web/index.html').read_text(encoding='utf-8')
    ids = re.findall(r'\bid="([^"]+)"', html)
    assert len(ids) == len(set(ids)), 'Duplicate HTML id'
    for path in re.findall(r'(?:src|href)="(/assets/[^"?]+)"', html):
        assert (ROOT/'live-web'/path.lstrip('/')).is_file(), path
    for profile in ('pose', 'full'):
        config = json.loads((ROOT/'config'/f'{profile}.json').read_text(encoding='utf-8'))
        for arg in config['args']:
            if arg.startswith('{ROOT}/greey0417/') and '/../validation-inputs/' not in arg:
                assert (ROOT/arg.removeprefix('{ROOT}/')).exists(), arg
    node = shutil.which('node')
    if node:
        for file in (ROOT/'live-web/assets').glob('*.js'):
            subprocess.run([node, '--check', str(file)], check=True)
    else:
        print('SKIP: Node.js unavailable; JS syntax check not run.', flush=True)
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], cwd=ROOT, check=True)
    print('PASS: source syntax, 28 asset hashes, config resources, fixture, static references and session/HTTP tests')


if __name__ == '__main__':
    main()
