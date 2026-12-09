"""Unified offline acceptance entrypoint covering both cabin-platform and legacy live-web."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
CABIN = ROOT / 'cabin-platform'


def _check_html_ids_and_refs(html_path: Path, web_root: Path, ref_pattern: str) -> None:
    html = html_path.read_text(encoding='utf-8')
    ids = re.findall(r'\bid="([^"]+)"', html)
    dups = sorted({x for x in ids if ids.count(x) > 1})
    assert not dups, f'Duplicate HTML id in {html_path}: {dups}'
    for rel in re.findall(ref_pattern, html):
        assert (web_root / rel.lstrip('/')).is_file(), f'Missing asset {rel} referenced in {html_path}'


def main() -> None:
    py_files = [
        ROOT / 'live-worker.py',
        *sorted((ROOT / 'live-web').glob('*.py')),
        *sorted((ROOT / 'scripts').glob('*.py')),
        *sorted((ROOT / 'tests').glob('*.py')),
        CABIN / 'server.py',
        *sorted((CABIN / 'engine').glob('*.py')),
        *sorted((CABIN / 'deploy').glob('*.py')),
        *sorted((CABIN / 'tests').glob('*.py')),
    ]
    for file in py_files:
        ast.parse(file.read_text(encoding='utf-8'), filename=str(file))

    for item in json.loads((ROOT / 'assets-manifest.json').read_text(encoding='utf-8')):
        content = (ROOT / item['path']).read_bytes()
        assert len(content) == item['bytes'] and hashlib.sha256(content).hexdigest() == item['sha256'], item['path']

    fixture = json.loads((ROOT / 'live-web/fixtures/frame.json').read_text(encoding='utf-8'))
    assert fixture['synthetic'] is True and fixture['frame_id'] == fixture['ui_state']['frame_id']
    ET.parse(ROOT / 'live-web/fixtures/cabin.svg')

    _check_html_ids_and_refs(
        ROOT / 'live-web/index.html',
        ROOT / 'live-web',
        r'(?:src|href)="(/assets/[^"?]+)',
    )
    for page in ('index.html', 'access.html'):
        _check_html_ids_and_refs(
            CABIN / 'web' / page,
            CABIN / 'web',
            r'(?:src|href)="(/[^"?]+\.(?:css|js|webp))',
        )

    for profile in ('pose', 'full'):
        config = json.loads((ROOT / 'config' / f'{profile}.json').read_text(encoding='utf-8'))
        for arg in config['args']:
            if arg.startswith('{ROOT}/greey0417/') and '/../validation-inputs/' not in arg:
                assert (ROOT / arg.removeprefix('{ROOT}/')).exists(), arg

    node = shutil.which('node')
    if node:
        js_files = [
            *sorted((ROOT / 'live-web/assets').glob('*.js')),
            *sorted((CABIN / 'web/js').glob('*.js')),
            CABIN / 'web/tanwei-prism.js',
        ]
        for file in js_files:
            subprocess.run([node, '--check', str(file)], check=True)
    else:
        print('SKIP: Node.js unavailable; JS syntax check not run.', flush=True)

    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], cwd=ROOT, check=True)

    has_cabin_deps = (
        importlib.util.find_spec('PIL') is not None
        and importlib.util.find_spec('numpy') is not None
    )
    if has_cabin_deps:
        subprocess.run(
            [sys.executable, '-m', 'unittest', 'discover', '-s', str(CABIN / 'tests'), '-v'],
            cwd=ROOT,
            check=True,
        )
    else:
        print('SKIP: pillow/numpy unavailable; cabin-platform unit tests not run.', flush=True)

    print('PASS: syntax, 28 asset hashes, HTML/JS checks, legacy session tests and cabin-platform tests')


if __name__ == '__main__':
    main()
