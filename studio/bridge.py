"""CHarter's local helper for the desktop app (the Claude artifact installed as an app).

The app starts this with its own Python, then talks to it through stdin/stdout, one JSON object per line:
    request  {"id": 7, "method": "GET" | "POST", "path": "/api/songs?scope=auto", "body": {...}}
    reply    {"id": 7, "status": 200, "data": {...}}
It serves the same routes as the HTTP server (server.api_call). Requests run on their own threads, so a slow
one (re-charting a part from the audio) doesn't hold up the rest. It ends when stdin closes, which happens
when the app's window closes.
"""

import faulthandler
import io
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

# stdout carries the protocol only: everything else that prints (libraries, progress) goes to stderr
_proto = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", newline="\n", line_buffering=False)
sys.stdout = sys.stderr
# Requests arrive on a private copy of the stdin pipe, and stdin itself becomes NUL. On Windows, while one
# thread waits in a read on the pipe, anything else that touches the standard input handle (a library's C
# runtime does, when its DLL loads: numpy, torch...) waits too, so the first import on a worker hung forever.
_in_fd = os.dup(0)
_null = os.open(os.devnull, os.O_RDONLY)
os.dup2(_null, 0)
sys.stdin = open(os.devnull, encoding="utf-8")
faulthandler.enable()
if os.environ.get("QC_HANG_DUMP"):              # debugging: dump every thread after N seconds
    faulthandler.dump_traceback_later(int(os.environ["QC_HANG_DUMP"]), exit=True)

from studio import server  # noqa: E402

_lock = threading.Lock()


def send(obj):
    line = json.dumps(obj, ensure_ascii=True, separators=(",", ":"))
    with _lock:
        _proto.write(line + "\n")
        _proto.flush()


def handle(req):
    rid = req.get("id")
    try:
        status, data = server.api_call(req.get("method", "GET"), req.get("path", "/"), req.get("body"))
    except Exception as e:                      # noqa: BLE001
        status, data = 500, {"error": str(e)}
    send({"id": rid, "status": status, "data": data})


def main():
    server.JOBS = server.Jobs()
    send({"id": 0, "status": 200, "data": {"ready": True, "app_dir": server.APP_DIR}})
    pool = ThreadPoolExecutor(max_workers=6)
    requests = io.TextIOWrapper(os.fdopen(_in_fd, "rb", buffering=0), encoding="utf-8")
    for line in requests:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            send({"id": None, "status": 400, "data": {"error": "bad JSON"}})
            continue
        pool.submit(handle, req)
    pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
