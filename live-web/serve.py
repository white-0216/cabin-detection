"""One local HTTP entrypoint for Raspberry Pi inference and hardware-free development."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from backends import MockBackend, ProcessBackend
from session import ApiError, Session

ROOT = Path(__file__).resolve().parent


def make_server(host='127.0.0.1', port=8766, mode='pi', session=None):
    session = session or Session(MockBackend() if mode == 'mock' else ProcessBackend())
    static = {'/': ROOT / 'index.html', '/index.html': ROOT / 'index.html'}
    for folder in ('assets', 'fixtures'):
        for file in (ROOT / folder).rglob('*'):
            if file.is_file() and file.suffix in ('.css', '.js', '.svg'):
                static['/' + file.relative_to(ROOT).as_posix()] = file

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, payload, status=200, content_type='application/json; charset=utf-8'):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, data, status=200):
            self.send_bytes(json.dumps(data, ensure_ascii=False).encode('utf-8'), status)

        def valid_host(self):
            port = self.server.server_port
            allowed = {f'{host}:{port}', f'127.0.0.1:{port}', f'localhost:{port}'}
            return self.headers.get('Host') in allowed

        def do_GET(self):
            if not self.valid_host():
                return self.send_json({'error': '访问主机不匹配'}, 403)
            parsed = urlparse(self.path)
            if parsed.path == '/api/live':
                return self.send_json(session.snapshot(parse_qs(parsed.query).get('since', [''])[0]))
            file = static.get(parsed.path)
            if not file:
                return self.send_json({'error': '接口或文件不存在'}, 404)
            kind = {'.js': 'text/javascript', '.css': 'text/css', '.html': 'text/html', '.svg': 'image/svg+xml'}[file.suffix]
            self.send_bytes(file.read_bytes(), content_type=kind+'; charset=utf-8')

        def do_POST(self):
            if not self.valid_host():
                return self.send_json({'error': '访问主机不匹配'}, 403)
            origin = self.headers.get('Origin')
            if origin and origin != 'http://' + self.headers.get('Host', ''):
                return self.send_json({'error': '请求来源不匹配'}, 403)
            path = urlparse(self.path).path
            if path not in ('/api/control', '/api/mock'):
                return self.send_json({'error': '接口不存在'}, 404)
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                return self.send_json({'error': '需要 application/json'}, 415)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 1024:
                    raise ApiError('请求大小无效', 413)
                self.connection.settimeout(5)
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ApiError('请求必须是 JSON 对象')
                if path == '/api/mock':
                    session.scenario(body.get('scenario'))
                else:
                    session.control(body.get('action'), body.get('profile', 'pose'), body.get('source', 'video'))
                self.send_json(session.snapshot())
            except ApiError as exc:
                self.send_json({'error': str(exc)}, exc.status)
            except (ValueError, TypeError, OSError) as exc:
                self.send_json({'error': str(exc)}, 400)

        def log_message(self, format, *args):
            if not self.path.startswith('/api/live'):
                super().log_message(format, *args)

    return ThreadingHTTPServer((host, port), Handler), session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('pi', 'mock'), default='pi')
    parser.add_argument('--host', default=os.environ.get('DMS_WEB_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('DMS_WEB_PORT', '8766')))
    args = parser.parse_args()
    if args.mode == 'mock' and args.host not in ('127.0.0.1', 'localhost'):
        parser.error('模拟服务只允许绑定本机 127.0.0.1 或 localhost')
    server, session = make_server(args.host, args.port, args.mode)
    print(f'Local dashboard: http://{args.host}:{server.server_port} (mode={args.mode})', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
        server.server_close()


if __name__ == '__main__':
    main()
