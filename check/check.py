"""Contract checks for the OCR service, run against a running container (check.sh starts it). Synthetic specimen
only (check/specimen_receipt.png: a generated page, made-up text); never a real document.

Usage: OCRBLAZE_CHECK_TOKEN=... python3 -I check.py http://127.0.0.1:18869            # a container with that token
       python3 -I check.py http://127.0.0.1:18869 --no-token                       # a container with no token
OCRBLAZE_CHECK_PDF=1: the container accepts PDFs (OCRBLAZE_PDF_MAX_BYTES=4194304); checks PDF pages instead of their
refusal.
OCRBLAZE_CHECK_LAYOUT=1: the container has the layout models (OCRBLAZE_LAYOUT_DIR); checks /ocr?layout=1 on a generated
table instead of its refusal (503 not_configured).
Stdlib only; the webp and downscale checks also need Pillow and are skipped without it. The token is never printed.
"""
import base64
import json
import os
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter
from io import BytesIO
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = sys.argv[1].rstrip("/")
NO_TOKEN = "--no-token" in sys.argv[2:]
TOKEN = os.environ.get("OCRBLAZE_CHECK_TOKEN", "")
PDF = os.environ.get("OCRBLAZE_CHECK_PDF") == "1"
LAYOUT = os.environ.get("OCRBLAZE_CHECK_LAYOUT") == "1"
MODEL = "pp-ocrv5-mobile-devanagari"
MAX_CONNECTIONS, HEADER_TIMEOUT = 16, 5  # the service's defaults
fails = []


def call(method, path, body=None, ctype=None, token=None, auth=None):
    req = urllib.request.Request(BASE + path, data=body, method=method)
    if ctype:
        req.add_header("Content-Type", ctype)
    if auth is not None:
        req.add_header("Authorization", auth)
    elif token is not None:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.headers.get("Content-Type") == "image/jpeg":  # /rotate's page
                return r.status, r.read()
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    except (ConnectionResetError, BrokenPipeError, urllib.error.URLError) as e:
        return None, {"error": type(e).__name__}


def call_raw(path, body, ctype, token=None):
    """POST returning (status, content type, raw bytes): /crop answers a PNG, not JSON."""
    req = urllib.request.Request(BASE + path, data=body, method="POST")
    req.add_header("Content-Type", ctype)
    if token is not None:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read()


def png_size(data):
    return struct.unpack(">II", data[16:24]) if data[:8] == b"\x89PNG\r\n\x1a\n" else None


def expect(name, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {got}" + ("" if ok else f" (want {want})"))
    if not ok:
        fails.append(name)


def png_chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)


def png_header_only(w, h, idat=zlib.compress(b"\x00" * 16)):
    """A tiny PNG that claims a huge size: must be refused before decoding (or, with `idat`, a real RGB one)."""
    return b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        png_chunk(b"IDAT", idat) + png_chunk(b"IEND", b"")


def png_second_header():
    """IHDR 64x64, an APNG frame box of 64x64, then IHDR 16x16 and 16x16 pixels."""
    ihdr = lambda s: struct.pack(">IIBBBBB", s, s, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr(64)) + png_chunk(b"acTL", struct.pack(">II", 1, 0)) + \
        png_chunk(b"fcTL", struct.pack(">IIIII", 0, 64, 64, 0, 0) + bytes(6)) + png_chunk(b"IHDR", ihdr(16)) + \
        png_chunk(b"IDAT", zlib.compress(b"\x00" * 16 * 49)) + png_chunk(b"IEND", b"")


def jpeg_scans(side, components, scans):
    """A progressive JPEG, every coefficient zero: one DC scan, then `scans` AC scans of a few bytes each."""
    def seg(marker, payload):
        return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload
    blocks = ((side + 7) // 8) ** 2
    one = bytes([1] + [0] * 15)  # a Huffman table of one 1-bit code
    ac = seg(0xDA, bytes([1, 1, 0, 1, 63, 0])) + bytes((-(-blocks // 16384) * 15 + 7) // 8)
    return (b"\xff\xd8" + seg(0xDB, bytes([0] + [1] * 64))
            + seg(0xC2, struct.pack(">BHHB", 8, side, side, components) + b"".join(bytes([i + 1, 0x11, 0]) for i in range(components)))
            + seg(0xC4, b"\x00" + one + b"\x00") + seg(0xC4, b"\x10" + one + b"\xe0")
            + seg(0xDA, bytes([components]) + b"".join(bytes([i + 1, 0]) for i in range(components)) + bytes(3))
            + bytes((blocks * components + 7) // 8) + ac * scans + b"\xff\xd9")


def table_page():
    """A made-up price list (needs Pillow): a title, a sentence and a ruled table of 5 rows by 4 columns."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (1240, 1000), "white")
    d = ImageDraw.Draw(img)
    big, font = ImageFont.load_default(size=44), ImageFont.load_default(size=28)
    d.text((80, 60), "Quarterly price list", font=big, fill="black")
    d.text((80, 140), "Prices below are for the sample shop and change every quarter.", font=font, fill="black")
    rows = [["Item", "Qty", "Price", "Total"], ["Paper", "12", "4.50", "54.00"], ["Pens", "30", "1.20", "36.00"],
            ["Folders", "8", "2.75", "22.00"], ["Stapler", "2", "9.90", "19.80"]]
    x0, y0, cw, rh = 80, 240, 270, 70
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            d.rectangle([x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh], outline="black", width=2)
            d.text((x0 + c * cw + 20, y0 + r * rh + 20), text, font=font, fill="black")
    return img, rows


def pdf_file(objects):
    """A PDF from its objects' bodies (object 1 the catalog), with a correct xref."""
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for i, body in enumerate(objects):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % (i + 1) + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return bytes(out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref))


def pdf_one_page(content, resources=b"<< >>", extra=()):
    def stream(body, data):
        return b"<< " + body + b" /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"
    return pdf_file([b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                     b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources " + resources + b" >>",
                     stream(b"", content), *(stream(b, d) for b, d in extra)])


png = open(os.path.join(HERE, "specimen_receipt.png"), "rb").read()

if "--read" in sys.argv[2:]:
    # check.sh run 4: the same pages through a fresh server, as /ocr or /ocr?<QUERY>, for its memory comparison.
    query = sys.argv[sys.argv.index("--read") + 1]
    from PIL import Image
    pages = [png]
    for img in (table_page()[0], Image.open(BytesIO(png)).convert("RGB").resize((2000, 1400))):
        buf = BytesIO()
        img.save(buf, "PNG")
        pages.append(buf.getvalue())
    got = [call("POST", "/ocr" + (f"?{query}" if query else ""), p, "image/png", token=TOKEN)[0] for p in pages * 2]
    expect(f"pages read as /ocr?{query}", got, [200] * len(got))
    sys.exit(1 if fails else 0)

if NO_TOKEN:
    # Fail closed: no token configured means not ready and every /ocr call refused, whatever is presented.
    expect("health not ready without a token", call("GET", "/health"), (503, {"status": "not_ready"}))
    expect("ocr refused without a configured token", call("POST", "/ocr", png, "image/png", token="x" * 64),
           (503, {"error": "not_configured"}))
    expect("ocr refused with no header either", call("POST", "/ocr", png, "image/png")[0], 503)
    expect("crop refused without a configured token", call("POST", "/crop?box=1,1,50,50", png, "image/png", token="x" * 64),
           (503, {"error": "not_configured"}))
    expect("rotate refused without a configured token", call("POST", "/rotate?rotate=90", png, "image/png", token="x" * 64),
           (503, {"error": "not_configured"}))
else:
    if len(TOKEN) < 32:
        sys.exit("set OCRBLAZE_CHECK_TOKEN (32+ characters) to the container's OCRBLAZE_SERVICE_TOKEN")
    s, b = call("GET", "/health")
    expect("health", (s, b), (200, {"status": "ready"}))

    # Token refusal, before the body is read or the path is looked up.
    expect("no token", call("POST", "/ocr", png, "image/png"), (401, {"error": "unauthorized"}))
    expect("wrong token", call("POST", "/ocr", png, "image/png", token=TOKEN[:-1] + ("A" if TOKEN[-1] != "A" else "B")),
           (401, {"error": "unauthorized"}))
    expect("wrong scheme", call("POST", "/ocr", png, "image/png", auth=f"Basic {TOKEN}")[0], 401)
    expect("unknown path needs the token too", call("GET", "/nope")[0], 401)
    expect("unknown path", call("GET", "/nope", token=TOKEN), (404, {"error": "not_found"}))
    expect("GET /ocr", call("GET", "/ocr", token=TOKEN)[0], 404)

    # The specimen page: contract shape, and parity with the Python reference's reading of it.
    want = json.load(open(os.path.join(HERE, "specimen_receipt.expected.json"), encoding="utf-8"))["lines"]
    lat = []
    for i in range(3):
        s, b = call("POST", "/ocr", png, "image/png", token=TOKEN)
        if s != 200:
            expect("specimen page", s, 200)
            break
        lat.append(b["latency_ms"])
    if s == 200:
        expect("specimen model", b["model"], MODEL)
        expect("specimen size", (b["width"], b["height"]), (900, 1300))
        shape = all(set(line) == {"text", "box", "score"} and len(line["box"]) == 4 and 0 <= line["score"] <= 1
                    for line in b["lines"])
        expect("specimen line shape", shape, True)
        got = [line["text"] for line in b["lines"]]
        same = sum((Counter(got) & Counter(want)).values())  # a multiset: "890.00" is printed twice
        print(f"     parity: {same}/{len(want)} reference lines reproduced exactly; latency ms {sorted(lat)}")
        if same / len(want) < 0.95:
            fails.append("parity")

    # Quarter turns: /rotate turns the page clockwise and re-encodes it from its pixels (no metadata); /ocr?rotate=
    # reads it turned. The specimen turned a quarter clockwise, read back with rotate=270, matches the reference lines.
    s, turned = call("POST", "/rotate?rotate=90", png, "image/png", token=TOKEN)
    expect("rotate answers a JPEG", (s, isinstance(turned, bytes) and turned[:2] == b"\xff\xd8"), (200, True))
    if s == 200:
        s, b = call("POST", "/ocr?rotate=270", turned, "image/jpeg", token=TOKEN)
        expect("turned page read upright: size", (s, b.get("width"), b.get("height")), (200, 900, 1300))
        same = sum((Counter(line["text"] for line in b.get("lines", [])) & Counter(want)).values())
        print(f"     rotate parity: {same}/{len(want)} reference lines reproduced exactly")
        if same / len(want) < 0.9:
            fails.append("rotate parity")
        s, back = call("POST", "/rotate?rotate=270", turned, "image/jpeg", token=TOKEN)
        s, b = call("POST", "/ocr", back, "image/jpeg", token=TOKEN) if s == 200 else (s, {})
        expect("rotate there and back: upright size", (s, b.get("width"), b.get("height")), (200, 900, 1300))
        # Upside down (a page scanned upside down) and read back upright.
        s, flipped = call("POST", "/rotate?rotate=180", png, "image/png", token=TOKEN)
        s, b = call("POST", "/ocr?rotate=180", flipped, "image/jpeg", token=TOKEN) if s == 200 else (s, {})
        expect("upside down read back upright: size", (s, b.get("width"), b.get("height")), (200, 900, 1300))
        same = sum((Counter(line["text"] for line in b.get("lines", [])) & Counter(want)).values())
        if same / len(want) < 0.9:
            fails.append("upside-down parity")
        # orient=auto finds the turn itself: an upright page reads exactly as without it, turned ones come back upright.
        s, plain = call("POST", "/ocr", png, "image/png", token=TOKEN)
        s, b = call("POST", "/ocr?orient=auto", png, "image/png", token=TOKEN)
        expect("orient=auto upright: no turn, same lines", (s, b.get("rotate"), b.get("lines") == plain.get("lines")),
               (200, 0, True))
        for turn, copy in ((90, turned), (180, flipped)):
            s, b = call("POST", "/ocr?orient=auto", copy, "image/jpeg", token=TOKEN)
            expect(f"orient=auto finds a page turned {turn}", (s, b.get("rotate"), b.get("width"), b.get("height")),
                   (200, 360 - turn, 900, 1300))
            same = sum((Counter(line["text"] for line in b.get("lines", [])) & Counter(want)).values())
            if same / len(want) < 0.9:
                fails.append(f"orient=auto parity {turn}")
    # channel=red reads the page's red channel alone. The specimen is printed in black, so it reads the same.
    s, b = call("POST", "/ocr?channel=red", png, "image/png", token=TOKEN)
    same = sum((Counter(line["text"] for line in b.get("lines", [])) & Counter(want)).values())
    expect("channel=red: black print is still read", (s, same / len(want) >= 0.95), (200, True))
    for path in ("/rotate", "/rotate?rotate=135", "/ocr?rotate=45", "/ocr?rotate=90&x=1", "/ocr?angle=90",
                 "/ocr?channel=blue", "/rotate?rotate=90&channel=red", "/ocr?orient=auto&rotate=90",
                 "/ocr?orient=sideways", "/ocr?orient=auto&orient=auto", "/rotate?orient=auto"):
        expect(f"bad rotation {path}", call("POST", path, png, "image/png", token=TOKEN), (400, {"error": "bad_rotate"}))
    expect("rotate needs the token", call("POST", "/rotate?rotate=90", png, "image/png"), (401, {"error": "unauthorized"}))
    expect("rotate over 4 MB refused", call("POST", "/rotate?rotate=90", b"\x00" * (4 * 1024 * 1024 + 1), "image/png",
                                            token=TOKEN), (413, {"error": "too_large"}))

    try:
        from PIL import Image
    except ImportError:
        print("skip webp and downscale checks (no Pillow here)")
    else:
        img = Image.open(BytesIO(png)).convert("RGB")
        buf = BytesIO()
        img.save(buf, "WEBP", quality=90)
        s, b = call("POST", "/ocr", buf.getvalue(), "image/webp", token=TOKEN)
        expect("webp accepted", (s, b.get("model")), (200, MODEL))
        buf = BytesIO()
        img.save(buf, "MPO", save_all=True, append_images=[img.copy()], quality=85)  # a phone's multi-picture JPEG
        s, b = call("POST", "/ocr", buf.getvalue(), "image/jpeg", token=TOKEN)
        expect("MPO accepted as image/jpeg", (s, b.get("model")), (200, MODEL))
        buf = BytesIO()
        img.resize((1400, 3200)).save(buf, "JPEG", quality=70)  # 4.48 MP, long side over 2000
        s, b = call("POST", "/ocr", buf.getvalue(), "image/jpeg", token=TOKEN)
        expect("long side capped at 2000", (s, max(b.get("width", 0), b.get("height", 0))), (200, 2000))
        buf = BytesIO()
        exif = Image.Exif()
        exif[0x010F] = "check-camera"  # Make; a phone writes GPS beside it
        img.save(buf, "JPEG", quality=85, exif=exif)
        s, b = call("POST", "/rotate?rotate=90", buf.getvalue(), "image/jpeg", token=TOKEN)
        expect("rotate drops the photo's EXIF", (s, b"Exif\x00" in b, b"check-camera" in b), (200, False, False))
        buf = BytesIO()
        img.resize((img.width * 3, img.height * 3)).save(buf, "JPEG", quality=70)  # 10.5 MP
        s, b = call("POST", "/ocr", buf.getvalue(), "image/jpeg", token=TOKEN)
        expect("over 4.5 MP refused before decoding", (s, b), (400, {"error": "bad_dimensions"}))

        # Memory: a full-size page twice (the second read of a size used to peak higher), then
        # four at once, the most the service queues. check.sh fails the run if the container's peak passes its limit.
        # On a slow machine the last of the four may wait past OCRBLAZE_QUEUE_WAIT_S and be answered busy; that is fine.
        buf = BytesIO()
        img.resize((2000, 1400)).save(buf, "PNG")
        full = buf.getvalue()
        expect("full-size page, twice", [call("POST", "/ocr", full, "image/png", token=TOKEN)[0] for _ in range(2)],
               [200, 200])
        got = []
        burst = [threading.Thread(target=lambda: got.append(call("POST", "/ocr", full, "image/png", token=TOKEN)[0]))
                 for _ in range(4)]
        for t in burst:
            t.start()
        for t in burst:
            t.join()
        expect("full-size pages, four at once: at least two read, the rest busy",
               (got.count(200) >= 2, got.count(200) + got.count(503)), (True, 4))

    # Crops: the padded box (4 px or an eighth of its height), redact boxes black, 640 px at most.
    expect("crop: no token", call("POST", "/crop?box=100,100,400,160", png, "image/png")[0], 401)
    s, ctype, data = call_raw("/crop?box=100,100,400,160&redact=150,110,250,150", png, "image/png", token=TOKEN)
    expect("crop: a PNG of the padded box", (s, ctype, png_size(data)), (200, "image/png", (314, 74)))
    s, _, wide = call_raw("/crop?box=0,0,900,100", png, "image/png", token=TOKEN)
    expect("crop: at most 640 px wide", (s, (png_size(wide) or (0,))[0]), (200, 640))
    s, b = call("POST", "/crop?box=100,100,400,160&box=0,0,900,100&redact=150,110,250,150", png, "image/png", token=TOKEN)
    expect("crop: several boxes from one decode, in order", (s, [png_size(base64.b64decode(c)) for c in b.get("crops", [])]),
           (200, [(314, 74), png_size(wide)]))
    expect("crop: at most 16 boxes", call("POST", "/crop?" + "&".join(["box=1,1,50,50"] * 17), png, "image/png", token=TOKEN),
           (400, {"error": "bad_geometry"}))
    expect("crop: no box", call("POST", "/crop?redact=1,1,5,5", png, "image/png", token=TOKEN), (400, {"error": "bad_geometry"}))
    expect("crop: box off the page", call("POST", "/crop?box=2000,2000,2100,2100", png, "image/png", token=TOKEN),
           (400, {"error": "bad_geometry"}))
    expect("crop: a bad redact box", call("POST", "/crop?box=1,1,50,50&redact=1,2", png, "image/png", token=TOKEN),
           (400, {"error": "bad_geometry"}))
    try:
        from PIL import Image
    except ImportError:
        print("skip crop pixel check (no Pillow here)")
    else:
        cut = Image.open(BytesIO(data)).convert("RGB")
        expect("crop: the redact box is black, the rest is the page",
               (cut.getpixel((107, 37)), any(cut.getpixel((x, 5)) != (0, 0, 0) for x in range(50))), ((0, 0, 0), True))

    # Lines: one box, read by the recogniser alone.
    expect("line: no token", call("POST", "/line?box=100,100,400,160", png, "image/png")[0], 401)
    s, page = call("POST", "/ocr", png, "image/png", token=TOKEN)
    best = max(page["lines"], key=lambda l: l["score"])
    xs, ys = [p[0] for p in best["box"]], [p[1] for p in best["box"]]
    s, b = call("POST", f"/line?box={int(min(xs))},{int(min(ys))},{int(max(xs)) + 1},{int(max(ys)) + 1}", png, "image/png",
                token=TOKEN)
    from difflib import SequenceMatcher
    expect("line: the page's best line, read alone", (s, b.get("model"), SequenceMatcher(None, b.get("text", ""), best["text"]).ratio() >= 0.8,
                                                      isinstance(b.get("score"), float)), (200, MODEL, True, True))
    for path in ("/line", "/line?box=1,1,50,50&box=1,1,60,60", "/line?box=1,1,50,50&redact=1,1,5,5", "/line?box=2000,2000,2100,2100",
                 "/line?box=50,1,1,50"):
        expect(f"line: bad geometry {path}", call("POST", path, png, "image/png", token=TOKEN), (400, {"error": "bad_geometry"}))

    # Layout and tables: off (503) until OCRBLAZE_LAYOUT_DIR is set; then the lines as /ocr gives them, plus blocks
    # and tables.
    for path in ("/ocr?layout=0", "/ocr?layout=1&layout=1", "/ocr?layout=yes"):
        expect(f"bad layout {path}", call("POST", path, png, "image/png", token=TOKEN), (400, {"error": "bad_layout"}))
    if not LAYOUT:
        expect("layout refused unless configured", call("POST", "/ocr?layout=1", png, "image/png", token=TOKEN),
               (503, {"error": "not_configured"}))
    else:
        try:
            from PIL import Image
        except ImportError:
            sys.exit("OCRBLAZE_CHECK_LAYOUT=1 needs Pillow (the check image)")
        timg, rows = table_page()
        buf = BytesIO()
        timg.save(buf, "PNG")
        tpng = buf.getvalue()
        s, plain = call("POST", "/ocr", tpng, "image/png", token=TOKEN)
        s, b = call("POST", "/ocr?layout=1", tpng, "image/png", token=TOKEN)
        expect("layout: the lines are /ocr's", (s, b.get("lines")), (200, plain.get("lines")))
        expect("layout: plain /ocr has no blocks", "blocks" in plain, False)
        types = [k["type"] for k in b.get("blocks", [])]
        n = len(b.get("lines", []))
        expect("layout: a table block, and every line in exactly one block",
               ("table" in types, sorted(i for k in b.get("blocks", []) for i in k["lines"])), (True, list(range(n))))
        t = (b.get("tables") or [{}])[0]
        grid = [["" for _ in range(t.get("cols", 0))] for _ in range(t.get("rows", 0))]
        for c in t.get("cells", []):
            grid[c["row"]][c["col"]] = c["text"]
        print(f"     layout: blocks {types}, table {t.get('rows')} x {t.get('cols')}")
        expect("layout: the table, cell by cell", grid, rows)
        expect("layout: its Markdown", t.get("markdown", "").splitlines()[:3],
               ["| Item | Qty | Price | Total |", "| --- | --- | --- | --- |", "| Paper | 12 | 4.50 | 54.00 |"])
        expect("layout: its HTML", (t.get("html", "")[:7], t.get("html", "").count("<tr>")), ("<table>", 5))
        # with the other options: the page turned (read back upright), the red channel
        buf = BytesIO()
        timg.rotate(90, expand=True).save(buf, "PNG")
        s, b = call("POST", "/ocr?rotate=90&layout=1&channel=red", buf.getvalue(), "image/png", token=TOKEN)
        expect("layout with rotate and channel=red", (s, b.get("width"), len(b.get("tables", []))), (200, 1240, 1))
        if PDF:
            buf = BytesIO()
            timg.save(buf, "PDF", resolution=150.0)
            s, b = call("POST", "/ocr?page=1&layout=1", buf.getvalue(), "application/pdf", token=TOKEN)
            expect("layout on a pdf page", (s, b.get("page"), len(b.get("tables", []))), (200, 1, 1))
    if not PDF:
        expect("PDF refused unless switched on", call("POST", "/ocr", png, "application/pdf", token=TOKEN)[0], 415)
    else:
        # Pages of a PDF, drawn in the sandboxed child (src/sandbox.rs). The specimen at 300 dpi renders back to its
        # own 900 x 1300 pixels.
        try:
            from PIL import Image
        except ImportError:
            sys.exit("OCRBLAZE_CHECK_PDF=1 needs Pillow (the check image)")
        img = Image.open(BytesIO(png)).convert("RGB")
        for name, mode in (("JPEG inside (phones, colour scanners)", "RGB"), ("fax G4 inside (office scanners)", "1")):
            buf = BytesIO()
            img.convert(mode).save(buf, "PDF", resolution=300.0)
            s, b = call("POST", "/ocr?page=1", buf.getvalue(), "application/pdf", token=TOKEN)
            expect(f"pdf page, {name}", (s, b.get("page"), b.get("pages"), b.get("width"), b.get("height"), b.get("model")),
                   (200, 1, 1, 900, 1300, MODEL))
            same = sum((Counter(line["text"] for line in b.get("lines", [])) & Counter(want)).values())
            print(f"     pdf parity ({name}): {same}/{len(want)} reference lines reproduced exactly")
            if same / len(want) < 0.8:
                fails.append(f"pdf parity {name}")
        jpdf = BytesIO()
        img.save(jpdf, "PDF", resolution=300.0)
        jpdf = jpdf.getvalue()
        s, b = call("POST", "/ocr?page=1&rotate=90", jpdf, "application/pdf", token=TOKEN)
        expect("pdf page turned", (s, b.get("width"), b.get("height")), (200, 1300, 900))
        for path in ("/ocr?page=1&channel=red", "/ocr?channel=red&page=1", "/ocr?page=1&rotate=90&channel=red"):
            s, b = call("POST", path, jpdf, "application/pdf", token=TOKEN)
            expect(f"pdf page with the red channel {path}", (s, b.get("page"), len(b.get("lines", [])) > 0), (200, 1, True))
        expect("pdf with no page= is not a picture", call("POST", "/ocr", jpdf, "application/pdf", token=TOKEN)[0], 415)
        for path in ("/ocr?page=2", "/ocr?page=0", "/ocr?page=x", "/ocr?page=123456", "/ocr?page=1&page=1"):
            expect(f"pdf: bad page {path}", call("POST", path, jpdf, "application/pdf", token=TOKEN), (400, {"error": "bad_page"}))
        expect("page= on a picture", call("POST", "/ocr?page=1", png, "image/png", token=TOKEN), (400, {"error": "bad_page"}))
        expect("pdf: not a PDF", call("POST", "/ocr?page=1", b"%PDF-1.7\n" + os.urandom(4096), "application/pdf", token=TOKEN),
               (400, {"error": "bad_pdf"}))
        expect("pdf over the size limit", call("POST", "/ocr?page=1", b"\x00" * (4 * 1024 * 1024 + 1), "application/pdf",
                                               token=TOKEN), (413, {"error": "too_large"}))
        # Hostile pages end their child, not the server: an image claiming 10.8 GB of pixels, a form drawing itself.
        side = 60000
        bomb = pdf_one_page(b"q 612 0 0 792 0 0 cm /Im0 Do Q", b"<< /XObject << /Im0 5 0 R >> >>", [(
            b"/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB /BitsPerComponent 8 "
            b"/Filter /FlateDecode" % (side, side), zlib.compress(b"\0" * (1 << 24), 9))])
        loop = pdf_one_page(b"/F0 Do", b"<< /XObject << /F0 5 0 R >> >>", [(
            b"/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /XObject << /F0 5 0 R >> >>",
            b"q 0.99 0 0 0.99 1 1 cm /F0 Do Q 0 0 1 1 re f")])
        for name, body in (("image bomb", bomb), ("self-drawing form", loop)):
            t = time.monotonic()
            s, b = call("POST", "/ocr?page=1", body, "application/pdf", token=TOKEN)
            print(f"     {name}: {s} {b} in {time.monotonic() - t:.1f} s")
            expect(f"pdf: {name} refused, quickly", (s in (200, 400), s == 200 or b.get("error") in
                   ("unreadable_pdf", "pdf_too_slow", "empty_page"), time.monotonic() - t < 25), (True, True, True))
        expect("pdf: the server still reads after them", call("POST", "/ocr?page=1", jpdf, "application/pdf", token=TOKEN)[0], 200)
    expect("declared type mismatch", call("POST", "/ocr", png, "image/jpeg", token=TOKEN),
           (415, {"error": "type_mismatch"}))
    expect("garbage", call("POST", "/ocr", b"not an image at all", "image/png", token=TOKEN),
           (400, {"error": "bad_image"}))
    expect("empty body", call("POST", "/ocr", b"", "image/png", token=TOKEN)[0], 400)
    expect("pixel bomb", call("POST", "/ocr", png_header_only(30000, 30000), "image/png", token=TOKEN),
           (400, {"error": "bad_dimensions"}))
    # A page whose short side rounds to no pixels once the long side is capped: refused, not a 500 or an empty JPEG.
    thin = png_header_only(1, 9000, zlib.compress(b"\x00\x00\x00\x00" * 9000))
    for path in ("/ocr", "/rotate?rotate=90"):
        expect(f"thin page {path}", call("POST", path, thin, "image/png", token=TOKEN), (400, {"error": "bad_dimensions"}))
    # A frame box checked against one header, then a smaller second header: refused, not a 500.
    expect("second png header", call("POST", "/ocr", png_second_header(), "image/png", token=TOKEN),
           (400, {"error": "bad_image"}))
    # A JPEG may carry any number of scans, each a pass over the whole picture: refused past 100, read below it.
    expect("jpeg: ten scans read", call("POST", "/ocr", jpeg_scans(64, 3, 10), "image/jpeg", token=TOKEN)[0], 200)
    expect("jpeg: 2000 scans refused", call("POST", "/ocr", jpeg_scans(64, 3, 2000), "image/jpeg", token=TOKEN),
           (400, {"error": "bad_image"}))
    # Refusals before the body is read still reach the client (the body is drained, not reset).
    expect("over 4 MB refused", call("POST", "/ocr", b"\x00" * (4 * 1024 * 1024 + 1), "image/png", token=TOKEN),
           (413, {"error": "too_large"}))
    expect("3 MB with no token refused", call("POST", "/ocr", b"\x00" * (3 * 1024 * 1024), "image/png"),
           (401, {"error": "unauthorized"}))

    # Connections past the limit are answered busy at once; a half-sent request is closed after the header budget.
    # Inside the container only (check.sh run 1): through Docker's port proxy the host side connects at once
    # whatever the service does, so the order the service sees connections in is not the order made here.
    host, port = urlsplit(BASE).hostname, urlsplit(BASE).port
    if os.environ.get("OCRBLAZE_CHECK_INSIDE") == "1":
        held = [socket.create_connection((host, port), timeout=3) for _ in range(MAX_CONNECTIONS + 2)]
        time.sleep(0.5)
        extra = []
        for s_ in held[-2:]:
            try:
                extra.append(s_.recv(64).split(b"\r\n")[0])
            except OSError as e:
                extra.append(type(e).__name__)
        expect("connections past the limit", extra, [b"HTTP/1.1 503 Service Unavailable"] * 2)
        held[0].sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n")  # and never the blank line
        held[0].settimeout(HEADER_TIMEOUT + 3)
        t = time.monotonic()
        try:
            closed = held[0].recv(64) == b""
        except OSError:
            closed = True
        expect("half-sent headers closed within the budget", (closed, time.monotonic() - t < HEADER_TIMEOUT + 2), (True, True))
        for s_ in held:
            s_.close()
    time.sleep(0.5)
    expect("health after errors", call("GET", "/health")[0], 200)

print("ALL OK" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
