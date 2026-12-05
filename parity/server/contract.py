"""Contract checks for ocrblaze's HTTP layer (src/server.rs), run on a `mock` engine (examples/mock.rs) inside
the reference image by parity/run.sh (part `server`): same machine, no network.

  1. check/check.py against ours: with a token (OCRBLAZE_CHECK_INSIDE=1), and --no-token.
  2. Only when OCRBLAZE_REF_SERVER names an HTTP server that ocrblaze was ported from (a Python service on
     RapidOCR; not part of this repository): the same raw requests to it and to ours; status line, headers (Date and
     random request ids masked), body and the stderr log lines must be byte-identical. Answers that carry the
     engine's own output compare status, headers and JSON shape only. Three server pairs: token, no token, and
     OCRBLAZE_MAX_PENDING=0 (busy paths). Without it this part prints SKIP.
  3. What only a mock can show: the queue-wait busy, an engine panic (500 internal), no page text in our log.

Usage (inside the container, files beside this one): python -I -B contract.py
"""
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from io import BytesIO

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REF_SERVER = os.environ.get("OCRBLAZE_REF_SERVER")
PY_CMD = ["python", "-I", "-B", REF_SERVER or ""]
RS_CMD = [os.path.join(HERE, "mock")]
TOKEN = secrets.token_hex(32)
BUSY = (b'HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json; charset=utf-8\r\n'
        b'Content-Length: 17\r\nConnection: close\r\n\r\n{"error": "busy"}')
fails = []


def expect(name, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"\n     got  {got!r}\n     want {want!r}"))
    if not ok:
        fails.append(name)


class Server:
    def __init__(self, name, cmd, port, **env):
        self.name, self.port = name, port
        self.log_path = f"/tmp/{name}.log"
        base = {k: v for k, v in os.environ.items() if k != "OCRBLAZE_SERVICE_TOKEN"}
        self.p = subprocess.Popen(cmd, env={**base, **env, "OCRBLAZE_PORT": str(port)}, stdout=subprocess.DEVNULL,
                                  stderr=open(self.log_path, "wb"))

    def up(self, want):
        for _ in range(400):
            if self.p.poll() is not None:
                sys.exit(f"{self.name} exited {self.p.returncode}: {open(self.log_path).read()[-2000:]}")
            out, _ = raw(self.port, b"GET /health HTTP/1.1\r\nX-Request-Id: poll\r\n\r\n", timeout=3)
            if out.startswith(b"HTTP/1.1 %d " % want):
                return self
            time.sleep(0.5)
        sys.exit(f"{self.name} did not come up")

    def logs(self):
        return [json.loads(line) for line in open(self.log_path, "rb").read().splitlines() if line.startswith(b"{")]

    def stop(self):
        self.p.send_signal(signal.SIGTERM)
        return self.p.wait(30)


def raw(port, data, timeout=15, half_close=False, chunks=None):
    """Send `data`, read to EOF. (bytes read, the error the client saw or None)."""
    err = None
    try:
        s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    except OSError as e:
        return b"", type(e).__name__
    out = b""
    try:
        s.sendall(data)
        if half_close:
            s.shutdown(socket.SHUT_WR)
        while True:
            c = s.recv(65536)
            if not c:
                break
            out += c
    except OSError as e:
        err = type(e).__name__
    s.close()
    return out, err


def shape(v):
    if isinstance(v, dict):
        return {k: shape(x) for k, x in v.items()}
    if isinstance(v, list):
        return [shape(v[0])] if v else []
    return type(v).__name__


def norm(out, engine=False):
    """Date and random request ids masked; with `engine`, the body is its JSON shape (or its magic bytes)."""
    out = re.sub(rb"\r\nDate: [^\r]*", b"\r\nDate: <date>", out)
    out = re.sub(rb"\r\nX-Request-Id: [0-9a-f]{12}4[0-9a-f]{3}\r\n", b"\r\nX-Request-Id: <random>\r\n", out)
    if engine and b"\r\n\r\n" in out:
        head, body = out.rsplit(b"\r\n\r\n", 1) if out.startswith(b"HTTP/1.1 100") else out.split(b"\r\n\r\n", 1)
        head = re.sub(rb"Content-Length: \d+", b"Content-Length: <n>", head)
        try:
            body = json.dumps(shape(json.loads(body))).encode()
        except ValueError:
            body = body[:3]
        out = head + b"\r\n\r\n" + body
    return out


def mask_logs(lines):
    out = []
    for f in lines:
        if f.get("rid") == "poll":
            continue
        f = dict(f)
        for k in ("total_ms", "load_s"):
            if k in f:
                f[k] = 0
        if isinstance(f.get("page_ms"), int):
            f["page_ms"] = 0
        if re.fullmatch(r"[0-9a-f]{12}4[0-9a-f]{3}", f.get("rid", "")):
            f["rid"] = "<random>"
        if "listen" in f:
            f["listen"] = f["listen"].rsplit(":", 1)[0]
        out.append(json.dumps(f))
    return sorted(out)


def R(method, path, body=None, ctype="image/png", auth=TOKEN, extra=(), ver="HTTP/1.1", cl=None, rid=True):
    first = f"{method} {path} {ver}" if ver else f"{method} {path}"
    h = ["Host: x"] + (["X-Request-Id: {RID}"] if rid else [])
    if auth:
        h.append(f"Authorization: Bearer {auth}")
    if ctype and body is not None:
        h.append(f"Content-Type: {ctype}")
    if cl is not None or body is not None:
        h.append(f"Content-Length: {len(body) if cl is None else cl}")
    return ("\r\n".join([first, *h, *extra]) + "\r\n\r\n").encode("latin-1") + (body or b"")


def png_of(img, fmt="PNG"):
    buf = BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


def png_header_only(w, h):  # check.py's pixel bomb
    import struct
    import zlib

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(b"\x00" * 16)) + chunk(b"IEND", b"")


PNG = open(os.path.join(HERE, "specimen_receipt.png"), "rb").read()
TINY = png_of(Image.new("RGB", (10, 10), "white"))
SMALL = png_of(Image.new("RGB", (16, 16), "white"))  # the mock's panic trigger
T = TOKEN

CASES = [  # (name, request, engine output in the answer)
    ("health", R("GET", "/health", auth=None), False),
    ("health HTTP/0.9", b"GET /health\r\n\r\n", False),
    ("health HTTP/0.9 with headers", b"GET /health\r\nX-Request-Id: {RID}\r\n\r\n", False),
    ("health HTTP/1.0", R("GET", "/health", auth=None, ver="HTTP/1.0"), False),
    ("health //", R("GET", "//health", auth=None), False),
    ("health ?query", R("GET", "/health?x=1", auth=None), False),
    ("health with a small body", R("GET", "/health", body=b"abc", auth=None), False),
    ("health Expect 100", R("GET", "/health", auth=None, extra=["Expect: 100-Continue"]), False),
    ("health, request line cut by EOF", b"GET /health HTTP/1.1", False, "half"),
    ("HEAD 501", R("HEAD", "/health", auth=None), False),
    ("PUT 501", R("PUT", "/ocr"), False),
    ("lowercase get 501", R("get", "/health", auth=None), False),
    ("no token", R("POST", "/ocr", PNG, auth=None), False),
    ("wrong token", R("POST", "/ocr", PNG, auth=T[:-1] + "g"), False),
    ("Basic scheme", R("POST", "/ocr", PNG, auth=None, extra=[f"Authorization: Basic {T}"]), False),
    ("bearer lowercase", R("GET", "/nope", auth=None, extra=[f"Authorization: bearer {T}"]), False),
    ("bearer spaced", R("GET", "/nope", auth=None, extra=[f"Authorization: Bearer   {T}  "]), False),
    ("bearer tab", R("GET", "/nope", auth=None, extra=[f"Authorization: Bearer\t{T}"]), False),
    ("bearer nbsp stripped", R("GET", "/nope", auth=None, extra=[f"Authorization: Bearer {T}\xa0"]), False),
    ("short token", R("GET", "/nope", auth="x" * 64), False),
    ("unknown path, no token", R("GET", "/nope", auth=None), False),
    ("unknown path", R("GET", "/nope"), False),
    ("GET /ocr", R("GET", "/ocr"), False),
    ("POST /health", R("POST", "/health", PNG), False),
    ("absolute URI", R("GET", "http://x/ocr"), False),
    *[(f"bad rotation {p}", R("POST", p, PNG), False)
      for p in ("/rotate", "/rotate?", "/rotate?rotate=135", "/ocr?rotate=45", "/ocr?rotate=90&x=1", "/ocr?angle=90",
                "/ocr?rotate", "/ocr?=90")],
    ("/ocr? is upright", R("POST", "/ocr?", PNG, ctype=None), False),
    ("rotation logged before 415", R("POST", "/ocr?rotate=90", PNG, ctype="application/pdf"), False),
    ("unsupported type", R("POST", "/ocr", PNG, ctype="application/pdf"), False),
    ("type with params", R("POST", "/ocr", b"", ctype=" IMAGE/PNG ; charset=x"), False),
    ("no Content-Length", R("POST", "/ocr", extra=["Content-Type: image/png"]), False),
    ("chunked", R("POST", "/ocr", extra=["Content-Type: image/png", "Transfer-Encoding: chunked"]) + b"5\r\nhello\r\n0\r\n\r\n",
     False),
    ("empty Transfer-Encoding", R("POST", "/ocr", b"hello", extra=["Transfer-Encoding: "]), False),
    ("Content-Length with a space", R("POST", "/ocr", b"hello", cl="5 "), False),
    ("Content-Length abc", R("POST", "/ocr", b"hello", cl="abc"), False),
    ("Content-Length 0", R("POST", "/ocr", b""), False),
    ("Content-Length 0005", R("POST", "/ocr", b"hello", cl="0005"), False),
    ("Content-Length 4300 digits", R("POST", "/ocr", b"hello", cl="0" * 4299 + "5"), False),
    ("Content-Length 5000 digits", R("POST", "/ocr", b"hello", cl="1" * 5000), False),
    ("Content-Length superscript", R("POST", "/ocr", b"", cl="\xb2"), False),
    ("over 4 MB", R("POST", "/ocr", b"x" * 10, cl=str(4 * 1024 * 1024 + 1)), False),
    ("no type, no length", R("POST", "/ocr"), False),
    ("Expect 100, no token", R("POST", "/ocr", auth=None, cl="10", ctype=None, extra=["Expect: 100-continue"]), False),
    ("Expect 100 on HTTP/1.0", R("POST", "/ocr", auth=None, cl="10", ver="HTTP/1.0", extra=["Expect: 100-continue"]),
     False),
    ("type mismatch", R("POST", "/ocr", PNG, ctype="image/jpeg"), False),
    ("garbage", R("POST", "/ocr", b"not an image at all"), False),
    ("pixel bomb", R("POST", "/ocr", png_header_only(30000, 30000)), False),
    ("10x10", R("POST", "/ocr", TINY), False),
    ("3 MB, no token, drained", R("POST", "/ocr", b"\x00" * (3 * 1024 * 1024), auth=None), False),
    *[(f"crop {q}", R("POST", "/crop" + q, PNG), False) for q in (
        "?" + "&".join(["box=1,1,50,50"] * 17), "", "?", "?redact=1,1,5,5", "?box=1,1,50,50&redact=1,2",
        "?box=2000,2000,2100,2100", "?box=1,1,50,50&x=1", "?box=1,1,50,50&redact", "?box=1,1,50,50&&",
        "?" + "&".join(["box=1,1,50,50"] * 19), "?box=1,1,50,50&redact=" + ";".join(["1,1,5,5"] * 33),
        "?box=1,1,50,50&redact=1,1,5,5&redact=2,2,3,3", "?box=%C2%B2,1,50,50", "?box=\xb9,1,50,50",
        "?box=1234567,1,50,50", "?box=1,1,50,50+", "?box=50,1,1,50", "?redact=\xb2,1,5,5&box=x")],
    *[(f"crop {q}", R("POST", "/crop" + q, PNG), True) for q in (
        "?box=100,100,400,160&redact=150,110,250,150", "?box=%E0%A5%A7%E0%A5%A6%E0%A5%A6,100,400,160&redact=",
        "?bo%78=100,100,400,160", "?box=100,100,400,160&box=0,0,900,100&redact=150,110,250,150;;")],
    ("crop, Expect 100", R("POST", "/crop?box=1,1,50,50", PNG, extra=["Expect: 100-continue"]), True),
    *[(f"line {q}", R("POST", "/line" + q, PNG), False) for q in (
        "", "?", "?box=1,1,50,50&box=1,1,60,60", "?box=1,1,50,50&redact=1,1,5,5", "?box=2000,2000,2100,2100",
        "?box=50,1,1,50", "?box=1,1,50,50&x", "?box=1,1,50,50&")],
    ("line", R("POST", "/line?box=60,40,400,71", PNG), True),
    ("ocr", R("POST", "/ocr", PNG), True),
    ("ocr turned", R("POST", "/ocr?rotate=180", PNG), True),
    ("rotate", R("POST", "/rotate?rotate=90", PNG), True),
    ("request id, 64 chars", R("GET", "/nope", rid=False, extra=["X-Request-Id: " + "aZ09._-" * 9 + "x"]), False),
    ("request id, 65 chars", R("GET", "/nope", rid=False, extra=["X-Request-Id: " + "a" * 65]), False),
    ("request id with a space", R("GET", "/nope", rid=False, extra=["X-Request-Id: a b"]), False),
    ("request id, first one wins", R("GET", "/nope", extra=["X-Request-Id: a b"]), False),
    ("bad version", b"GET / HTTP/1.x\r\n\r\n", False),
    ("HTTP/2.0", b"GET / HTTP/2.0\r\n\r\n", False),
    ("HTTP/1.1.1", b"GET / HTTP/1.1.1\r\n\r\n", False),
    ("HTTP/ 11-digit", b"GET / HTTP/12345678901.1\r\n\r\n", False),
    ("HTTP/1.\xb9", b"GET / HTTP/1.\xb9\r\n\r\n", False),
    ("one word", b"GET\r\n\r\n", False),
    ("POST HTTP/0.9", b"POST /ocr\r\n\r\n", False),
    ("four words", b"GET /a b HTTP/1.1\r\n\r\n", False),
    ("four words, latin-1 and quotes", b"G'ET /a\xe9\"b\x85 c\xad HTTP/1.1\r\n\r\n", False),
    ("four words, a quote", b"GET /it's x HTTP/1.1\r\n\r\n", False),
    ("whitespace split", b"GET\x1c/health\xa0HTTP/1.1\r\n\r\n", False),
    ("blank line", b"\r\n", False),
    ("nothing", b"", False, "half"),
    ("request line over 8 KB", b"GET /" + b"a" * 9000 + b" HTTP/1.1\r\n\r\n", False),
    ("request line at 8 KB", b"GET /" + b"a" * (8192 - 16) + b" HTTP/1.1\r\n\r\n", False),
    ("header over 8 KB", b"GET /health HTTP/1.1\r\nX: " + b"a" * 9000 + b"\r\n\r\n", False),
    ("HEAD, header over 8 KB", b"HEAD /health HTTP/1.1\r\nX: " + b"a" * 9000 + b"\r\n\r\n", False),
    ("31 headers", b"GET /health HTTP/1.1\r\n" + b"".join(b"X-%d: v\r\n" % i for i in range(31)) + b"\r\n", False),
    ("32 headers", b"GET /health HTTP/1.1\r\n" + b"".join(b"X-%d: v\r\n" % i for i in range(32)) + b"\r\n", False),
    ("bare CR splits a header", f"GET /nope HTTP/1.1\r\nX-A: 1\rAuthorization: Bearer {T}\r\n\r\n".encode(), False),
    ("continuation", f"GET /nope HTTP/1.1\r\nAuthorization: Bearer\r\n {T}\r\n\r\n".encode(), False),
    ("bad name ends the headers", f"GET /nope HTTP/1.1\r\nBad Name: x\r\nAuthorization: Bearer {T}\r\n\r\n".encode(),
     False),
    ("first Authorization wins",
     f"GET /nope HTTP/1.1\r\nAuthorization: Bearer x\r\nAuthorization: Bearer {T}\r\n\r\n".encode(), False),
    ("missing name skipped", f"GET /nope HTTP/1.1\r\n: x\r\nAuthorization: Bearer {T}\r\n\r\n".encode(), False),
    ("From line skipped", f"GET /nope HTTP/1.1\r\nFrom x\r\nAuthorization: Bearer {T}\r\n\r\n".encode(), False),
    ("headers cut by EOF", f"GET /nope HTTP/1.1\r\nAuthorization: Bearer {T}\r\n".encode(), False, "half"),
]


def run_cases(py, rs, cases, prefix):
    for i, (name, req, engine, *opt) in enumerate(cases):
        req = req.replace(b"{RID}", b"%s%03d" % (prefix.encode(), i))
        got = [raw(s.port, req, half_close=bool(opt)) for s in (py, rs)]
        expect(f"{prefix} {name}", (norm(got[1][0], engine), got[1][1]), (norm(got[0][0], engine), got[0][1]))


def held_connections(port, n):
    """n idle connections at once: the ones past OCRBLAZE_MAX_CONNECTIONS answered busy; then the first sends half its
    headers and must be closed within the header budget."""
    t = time.monotonic()
    held = [socket.create_connection(("127.0.0.1", port), timeout=10) for _ in range(n)]
    time.sleep(0.5)
    extra = []
    for s in held[-2:]:
        out = b""
        while chunk := s.recv(4096):
            out += chunk
        extra.append(out)
    held[0].sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n")
    try:
        closed = held[0].recv(64) == b""
    except OSError:
        closed = True
    took = time.monotonic() - t
    for s in held:
        s.close()
    print(f"     port {port}: half-sent headers closed {took:.2f} s after connecting")
    return extra, closed, 4.5 < took < 6.5


def stalled_upload(port, rid, close):
    s = socket.create_connection(("127.0.0.1", port), timeout=15)
    s.sendall(R("POST", "/ocr", cl="1000", extra=["Content-Type: image/png"]).replace(b"{RID}", rid.encode()) + b"x" * 10)
    t = time.monotonic()
    if close:
        s.close()
        return None
    out = b""
    while chunk := s.recv(65536):
        out += chunk
    s.close()
    return out, 4.5 < time.monotonic() - t < 6.5


def sigterm(srv):
    """A page in flight when SIGTERM comes is still answered; new connections are refused; exit 0."""
    got = {}
    t = threading.Thread(target=lambda: got.update(r=raw(srv.port, R("POST", "/ocr", PNG).replace(b"{RID}", b"term"),
                                                         timeout=60)))
    t.start()
    time.sleep(1.5)
    srv.p.send_signal(signal.SIGTERM)
    time.sleep(1.5)
    refused = raw(srv.port, b"GET /health HTTP/1.1\r\n\r\n", timeout=3)[1]
    t.join()
    return got["r"][0].split(b"\r\n")[0], refused, srv.p.wait(20)


def phase(name, env_py, env_rs, want_health, cases, extra=None):
    print(f"== {name}: reference server vs ours")
    py = Server(f"py-{name}", PY_CMD, 8868, **env_py)
    rs = Server(f"rs-{name}", RS_CMD, 8869, **env_rs)
    py.up(want_health), rs.up(want_health)
    run_cases(py, rs, cases, name)
    if extra:
        extra(py, rs)
    else:
        py.stop(), rs.stop()
    got, want = mask_logs(rs.logs()), mask_logs(py.logs())
    expect(f"{name} log lines ({len(want)})", [x for x in got if x not in want], [x for x in want if x not in got])
    expect(f"{name} log line count", len(got), len(want))


def extra_token(py, rs):
    for label, fn in (("connections past the limit; half-sent headers closed", lambda s: held_connections(s.port, 18)),
                      ("upload stalled: closed after the body budget, no answer",
                       lambda s: stalled_upload(s.port, "stall", False)),
                      ("client gone mid-upload", lambda s: stalled_upload(s.port, "gone", True))):
        got = [fn(s) for s in (py, rs)]
        expect(f"token {label}", got[1], got[0])
        if label.startswith("connections"):
            expect("token busy answer bytes", got[1][0], [BUSY, BUSY])
        time.sleep(0.5)
    got = [None, None]
    threads = [threading.Thread(target=lambda i=i, s=s: got.__setitem__(i, sigterm(s))) for i, s in enumerate((py, rs))]
    [t.start() for t in threads], [t.join() for t in threads]
    expect("token SIGTERM: in-flight page answered, new connections refused, exit 0", got[1], got[0])
    expect("token SIGTERM outcome", got[1], (b"HTTP/1.1 200 OK", "ConnectionRefusedError", 0))


def extra_busy(py, rs):
    got = [held_connections(s.port, 4)[0] for s in (py, rs)]
    expect("busy connections past OCRBLAZE_MAX_CONNECTIONS=2", got[1], got[0])
    for s in (py, rs):
        s.p.send_signal(signal.SIGINT)
    expect("busy SIGINT: exit 0", [rs.p.wait(20), py.p.wait(20)], [0, 0])


def main():
    # 1. check.py against ours
    for label, env, args, health in (("token", {"OCRBLAZE_SERVICE_TOKEN": TOKEN}, [], 200), ("no token", {}, ["--no-token"], 503)):
        print(f"== check.py against ours, {label}")
        rs = Server(f"rs-check-{label.replace(' ', '')}", RS_CMD, 8869, **env).up(health)
        r = subprocess.run(["python", "-I", "-B", os.path.join(HERE, "check.py"), "http://127.0.0.1:8869", *args],
                           env={**os.environ, "OCRBLAZE_CHECK_TOKEN": TOKEN, "OCRBLAZE_CHECK_INSIDE": "1"})
        expect(f"check.py {label}", r.returncode, 0)
        text = open(rs.log_path, "rb").read()
        expect(f"check.py {label}: no recognised text in our log",
               re.search(rb"(?i)namuna|petrol|grand total|krishna", text), None)
        rs.stop()

    # 2. the reference server vs ours
    tok = {"OCRBLAZE_SERVICE_TOKEN": TOKEN}
    if REF_SERVER:
        part2(tok)
    else:
        print("== SKIP reference server vs ours: OCRBLAZE_REF_SERVER not set")
    part3()


def part2(tok):
    phase("token", tok, {**tok, "MOCK_READ_MS": "3000"}, 200, CASES, extra_token)
    no_token = [c for c in CASES if c[0] in ("health", "health HTTP/0.9", "no token", "short token", "unknown path",
                                             "POST /health", "bad rotation /rotate", "3 MB, no token, drained",
                                             "type mismatch", "bad version")]
    no_token += [("crop", R("POST", "/crop?box=1,1,50,50", PNG), False), ("line", R("POST", "/line?box=1,1,9,9", PNG), False)]
    phase("notoken", {}, {}, 503, no_token)
    busy = {**tok, "OCRBLAZE_MAX_PENDING": "0", "OCRBLAZE_CROP_MAX_PENDING": "0", "OCRBLAZE_MAX_CONNECTIONS": "2"}
    busy_cases = [c for c in CASES if c[0] in ("ocr", "rotate", "line", "crop ?box=100,100,400,160&redact=150,110,250,150",
                                               "bad rotation /rotate", "crop ?box=1,1,50,50&redact=1,2", "unsupported type",
                                               "over 4 MB", "Expect 100, no token")]
    busy_cases += [("ocr, Expect 100", R("POST", "/ocr", PNG, extra=["Expect: 100-continue"]), False)]
    phase("busy", busy, busy, 200, [(n, r, False, *o) for n, r, _, *o in busy_cases], extra_busy)



def part3():
    # 3. ours only: the queue-wait busy and an engine panic
    print("== ours only")
    rs = Server("rs-only", RS_CMD, 8869, OCRBLAZE_SERVICE_TOKEN=TOKEN, MOCK_READ_MS="2500", OCRBLAZE_QUEUE_WAIT_S="1").up(200)
    got = []
    burst = [threading.Thread(target=lambda: got.append((raw(rs.port, R("POST", "/ocr", PNG, rid=False))[0]
                                                         .split(b"\r\n")[0], time.monotonic()))) for _ in range(2)]
    t = time.monotonic()
    [b.start() for b in burst], [b.join() for b in burst]
    got.sort(key=lambda g: g[1])
    expect("queue wait: one busy after OCRBLAZE_QUEUE_WAIT_S, one read", [(g[0], g[1] - t < 2) for g in got],
           [(b"HTTP/1.1 503 Service Unavailable", True), (b"HTTP/1.1 200 OK", False)])
    out, _ = raw(rs.port, R("POST", "/ocr", SMALL).replace(b"{RID}", b"boom"))
    expect("engine panic: 500 internal", out.split(b"\r\n\r\n")[-1], b'{"error": "internal"}')
    rs.stop()
    lines = [f for f in rs.logs() if f.get("rid") == "boom"]
    expect("engine panic: internal_error, then the request line",
           [(f["event"], f.get("error"), f.get("status")) for f in lines],
           [("internal_error", "panic", None), ("request", None, 500)])
    expect("nothing but JSON lines on our stderr",
           [line for line in open(rs.log_path, "rb").read().splitlines() if not line.startswith(b"{")], [])



main()
print("ALL OK" if not fails else f"FAILED ({len(fails)}): {fails}")
sys.exit(1 if fails else 0)
