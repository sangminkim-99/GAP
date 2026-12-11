"""Serve a loopback-only dashboard and periodically pull small scalar snapshots."""
import argparse
import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import threading


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--interval', type=int, default=60)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    cache = root/'results/dashboard'
    cache.mkdir(parents=True, exist_ok=True)
    state_file = cache/'state.json'
    lock = threading.Lock()
    state = json.loads(state_file.read_text()) if state_file.exists() else dict(jobs=[], error='Waiting for first Dirac snapshot')

    def collect():
        nonlocal state
        while True:
            try:
                completed = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12', 'dirac.3dv.kr',
                                            'cd ~/robotics/GAP && .venv-official/bin/python -m scripts.export_dashboard'],
                                           capture_output=True, text=True, timeout=55, check=True)
                latest = json.loads(completed.stdout)
                latest['received'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                temporary = state_file.with_suffix('.tmp')
                temporary.write_text(json.dumps(latest, separators=(',', ':')))
                temporary.replace(state_file)
                with lock:
                    state = latest
            except Exception as exc:
                with lock:
                    state = dict(state, error=f'Snapshot refresh failed ({type(exc).__name__}); displaying last successful snapshot')
            threading.Event().wait(args.interval)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root/'web/monitor'), **kw)

        def do_GET(self):
            if self.path.split('?')[0] == '/api/state':
                with lock:
                    data = json.dumps(state, allow_nan=False).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                super().do_GET()

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    (cache/'server.json').write_text(json.dumps(dict(pid=os.getpid(), url=f'http://127.0.0.1:{server.server_port}',
                                                   refresh_seconds=args.interval), indent=2)+'\n')
    threading.Thread(target=collect, daemon=True).start()
    print(f'GAP local monitor: http://127.0.0.1:{server.server_port}', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
