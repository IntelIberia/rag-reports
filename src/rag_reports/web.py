"""Tiny local web UI: one page and a JSON endpoint."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Callable

from .answer import Answer
from .index import Index

MAX_BODY = 16 * 1024


def _page() -> bytes:
    return resources.files("rag_reports").joinpath("static/index.html").read_bytes()


def make_server(index: Index, ask: Callable[[str], Answer], host="127.0.0.1", port=8765) -> ThreadingHTTPServer:
    page = _page()
    lock = threading.Lock()  # local models handle one request at a time anyway

    class Handler(BaseHTTPRequestHandler):
        server_version = "rag-reports"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code, ctype, data: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code, obj):
            self._send(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/":
                return self._send(200, "text/html; charset=utf-8", page)
            if path == "/api/status":
                return self._json(200, {"chunks": len(index), "docs": index.docs, "embed_model": index.meta.get("embed_model")})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/ask":
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length < 0:
                    raise ValueError
            except ValueError:
                return self._json(400, {"error": "invalid Content-Length"})
            if length > MAX_BODY:
                return self._json(413, {"error": "question too long"})
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise ValueError
                question = data.get("question", "")
            except ValueError:
                return self._json(400, {"error": "invalid JSON"})
            if not isinstance(question, str) or not question.strip():
                return self._json(400, {"error": "empty question"})
            try:
                with lock:
                    result = ask(question)
            except Exception as e:  # show backend errors in the page instead of a dead request
                print(f"error: {e}", file=sys.stderr)
                return self._json(502, {"error": str(e)})
            self._json(200, result.to_dict())

    return ThreadingHTTPServer((host, port), Handler)
