"""Opt-in real hardware smoke test; never run as part of the offline check."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'live-web'))
from serve import make_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=('video', 'camera'), default='video')
    args = parser.parse_args()
    server, session = make_server(port=0, mode='pi')
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'

    def request(action=None):
        body = json.dumps({'action': action, 'profile': 'pose', 'source': args.source}).encode() if action else None
        url = base + ('/api/control' if action else '/api/live')
        with urlopen(Request(url, data=body, headers={'Content-Type': 'application/json'}), timeout=20) as response:
            return json.load(response)

    def wait_frame(after=0):
        end = time.monotonic()+30
        while time.monotonic() < end:
            data = request()
            if data['status'] == 'error':
                raise RuntimeError(data['error'])
            if data.get('frame', {}).get('sequence', 0) > after:
                return data['frame']
            time.sleep(0.05)
        raise TimeoutError('No new real inference frame within 30 seconds')

    try:
        request('start')
        first = wait_frame()
        assert first['jpeg'] and first['frame_id'] == first['ui_state']['frame_id']
        assert first['observation_version'] == 1
        assert first['observations']['target_count']['value'] == first['ui_state']['target_count']
        assert all(event['synthetic'] is False and event['frame_id'] == first['frame_id']
                   for event in first['events'])
        process = session.backend.proc
        assert request('pause')['status'] == 'paused'
        assert request('resume')['status'] == 'running'
        last = wait_frame(first['sequence'])
        stopped = request('stop')
        assert stopped['status'] == 'stopped' and stopped['occupied'] is None
        assert process.poll() is not None and session.backend.proc is None
        print(json.dumps({'result': 'PASS', 'mode': 'pi', 'source': args.source,
                          'first_frame': first['frame_id'], 'last_frame': last['frame_id'],
                          'processing_ms': last['processing_ms'], 'worker_reaped': True}))
    finally:
        session.close()
        server.shutdown()
        thread.join()
        server.server_close()


if __name__ == '__main__':
    main()
