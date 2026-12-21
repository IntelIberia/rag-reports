"""In-memory HTTP responses and deterministic embeddings for tests."""

import hashlib
import json
import re
import sys
import io
from unittest import mock
from urllib.parse import urlparse
from pathlib import Path

# Lets the tests run from a fresh clone without `pip install -e .`
SRC = str(Path(__file__).resolve().parent.parent / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

DIM = 256


def hash_embed(text):
    vec = [0.0] * DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) < 3:
            continue
        vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    if not any(vec):
        vec[0] = 1e-6
    return vec


def default_reply(prompt):
    labels = re.findall(r"^\[(.+?:\d+)\]$", prompt, re.M)
    return f"The report says so [{labels[0]}]." if labels else "Not found in the documents."


class FakeServer:
    def __init__(self):
        self.requests = []
        self.reply = default_reply
        self.url = "http://model.test"
        self.patch = mock.patch("urllib.request.urlopen", side_effect=self.respond)
        self.patch.start()

    def respond(self, req, **kwargs):
        path = urlparse(req.full_url).path
        body = json.loads(req.data)
        self.requests.append((path, body, dict(req.header_items())))
        if path == "/api/embeddings":
            out = {"embedding": hash_embed(body["prompt"])}
        elif path == "/v1/embeddings":
            out = {"data": [{"index": i, "embedding": hash_embed(t)} for i, t in enumerate(body["input"])]}
        elif path == "/api/chat":
            out = {"message": {"content": self.reply(body["messages"][-1]["content"])}}
        elif path == "/v1/chat/completions":
            out = {"choices": [{"message": {"content": self.reply(body["messages"][-1]["content"])}}]}
        else:
            raise AssertionError(f"unexpected endpoint: {path}")
        return io.BytesIO(json.dumps(out).encode())

    def paths(self):
        return [p for p, _, _ in self.requests]

    def close(self):
        self.patch.stop()


def minimal_pdf(pages):
    """Build a small multi-page PDF with plain Helvetica text."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", None,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        lines = b"".join(b"(" + ln.encode("latin-1") + b") Tj T* " for ln in text.split("\n"))
        stream = b"BT /F1 11 Tf 50 780 Td 14 TL " + lines + b"ET"
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        content_id = len(objs)
        objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                    b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % content_id)
        kids.append(len(objs))
    objs[1] = b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % k for k in kids) + b"] /Count %d >>" % len(kids)
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    x = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, x)
    return bytes(out)


def request(handler, path, method="GET", body=b"", headers=None):
    headers = dict(headers or {})
    headers.setdefault("Content-Length", str(len(body)))
    raw = f"{method} {path} HTTP/1.0\r\n"
    raw += "".join(f"{key}: {value}\r\n" for key, value in headers.items())

    class Connection:
        def __init__(self):
            self.output = io.BytesIO()

        def makefile(self, *args):
            return io.BytesIO(raw.encode() + b"\r\n" + body)

        def sendall(self, data):
            self.output.write(data)

    conn = Connection()
    handler(conn, ("127.0.0.1", 12345), None)
    head, data = conn.output.getvalue().split(b"\r\n\r\n", 1)
    lines = head.decode().split("\r\n")
    fields = dict(line.split(": ", 1) for line in lines[1:])
    return int(lines[0].split()[1]), fields.get("Content-Type"), data
