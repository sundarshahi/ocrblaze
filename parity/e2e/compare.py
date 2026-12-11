"""ocrblaze next to the Python reference (parity/reference/reference.py), inside the reference image
(parity/run.sh e2e): every page goes to the Rust server over HTTP and to the reference in-process, and every answer
is compared exactly (status and JSON; /ocr's latency_ms aside; crops as pixels; /rotate's JPEG byte for byte).

Pages are synthetic only: rendered text in the image's fonts, random words and digits, never a real document. They
come as PNG, JPEG (EXIF orientations, MPO), WEBP, over 2000 px (the INTER_AREA cap), and with ?rotate=; each read page
also gets /line on some of its boxes, /crop with redact boxes, and /rotate.

Usage (in the image): python -I compare.py /path/to/ocrblaze MODELS_DIR [pages] [seed]
"""
import base64
import http.client
import io
import json
import os
import random
import subprocess
import sys
import time

from PIL import Image, ImageDraw, ImageFilter, ImageFont

RUST, MODELS = sys.argv[1], sys.argv[2]
PAGES = int(sys.argv[3]) if len(sys.argv) > 3 else 40
rnd = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 20261205)
TOKEN = "t" * 48
RS = 8869
sys.path.insert(0, "/opt/reference")  # the reference image (parity/reference/Dockerfile)
from reference import REC, OcrError, Reference  # noqa: E402

REF = Reference(MODELS)


def start():
    env = dict(os.environ, OCRBLAZE_SERVICE_TOKEN=TOKEN, OCRBLAZE_HOST="127.0.0.1", OCRBLAZE_QUEUE_WAIT_S="120",
               OCRBLAZE_PAGE_TIMEOUT_S="120", OCRBLAZE_BODY_TIMEOUT_S="60", OCRBLAZE_PORT=str(RS),
               OCRBLAZE_MODEL_DIR=MODELS, OCRBLAZE_RECOGNIZER=REC)
    proc = subprocess.Popen([RUST], env=env, stderr=subprocess.DEVNULL)
    for _ in range(240):
        try:
            c = http.client.HTTPConnection("127.0.0.1", RS, timeout=2)
            c.request("GET", "/health")
            if c.getresponse().status == 200:
                return proc
        except OSError:
            pass
        time.sleep(0.5)
    sys.exit("ocrblaze did not come up")


def call(path, body, ctype):
    c = http.client.HTTPConnection("127.0.0.1", RS, timeout=300)
    c.request("POST", path, body, {"Content-Type": ctype, "Authorization": f"Bearer {TOKEN}"})
    r = c.getresponse()
    data = r.read()
    if r.getheader("Content-Type", "").startswith("application/json"):
        j = json.loads(data)
        j.pop("latency_ms", None)
        if "crops" in j:  # PNG bytes may differ between encoders; the pixels may not
            j["crops"] = [pixels(base64.b64decode(c)) for c in j["crops"]]
        return r.status, j
    if r.getheader("Content-Type") == "image/png":
        return r.status, pixels(data)
    return r.status, data


def expected(path, body, ctype):
    """The reference's answer to the same request, in call()'s form; a refusal as the server answers it."""
    try:
        return expected_ok(path, body, ctype)
    except OcrError as e:
        return e.status, {"error": e.code}


def expected_ok(path, body, ctype):
    route, _, query = path.partition("?")
    q = dict(kv.split("=", 1) for kv in query.split("&") if kv)
    box = lambda t: [int(v) for v in t.split(",")]  # noqa: E731
    if route == "/ocr":
        return 200, REF.ocr(body, ctype, int(q["rotate"]) if "rotate" in q else None)
    if route == "/line":
        return 200, REF.line(body, ctype, box(q["box"]))
    if route == "/rotate":
        return 200, REF.rotate(body, ctype, int(q["rotate"]))
    boxes = [box(kv.split("=", 1)[1]) for kv in query.split("&") if kv.startswith("box=")]
    redact = [box(r) for r in q.get("redact", "").split(";") if r]
    return 200, {"crops": [pixels(p) for p in REF.crops(body, ctype, boxes, redact)]}


def pixels(png):
    im = Image.open(io.BytesIO(png))
    return [im.mode, im.size, im.tobytes()]


FONTS = [p for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
         if os.path.exists(p)]
WORDS = ["NAME", "SAMPLE", "TOTAL", "Date", "Citizenship", "No.", "District", "Ward", "PAN", "Amount", "Rs", "VAT",
         "Passport", "TEST", "Kathmandu", "Invoice", "Qty", "Rate", "Grand Total", "Sex", "M", "F", "Issued"]


def font(size):
    return ImageFont.truetype(rnd.choice(FONTS), size) if FONTS else ImageFont.load_default(size)


def page():
    w, h = rnd.choice([(900, 1300), (1385, 2000), (2000, 1400), (1900, 1300), (640, 480), (2400, 1800), (1240, 1754),
                       (300, 40), (60, 900), (1600, 120)])
    bg = tuple(rnd.randint(200, 255) for _ in range(3))
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    y = rnd.randint(2, 30)
    while y < h - 10:
        size = rnd.randint(12, 60)
        f = font(size)
        x = rnd.randint(2, max(3, w // 5))
        while x < w - 20 and rnd.random() < 0.85:
            text = rnd.choice(WORDS) if rnd.random() < 0.6 else "".join(rnd.choice("0123456789<-/:.,") for _ in range(rnd.randint(2, 14)))
            ink = tuple(rnd.randint(0, 90) for _ in range(3))
            d.text((x, y), text, fill=ink, font=f)
            x += int(d.textlength(text, font=f)) + rnd.randint(8, 60)
        y += int(size * rnd.uniform(1.1, 2.4))
    if rnd.random() < 0.4:
        im = im.rotate(rnd.uniform(-6, 6), resample=Image.BICUBIC, expand=True, fillcolor=bg)
    if rnd.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rnd.uniform(0.3, 1.2)))
    return im


def encode(im):
    kind = rnd.choice(["png", "jpeg", "jpeg", "jpeg-exif", "webp", "mpo"])
    buf = io.BytesIO()
    if kind == "png":
        im.save(buf, "PNG")
        return buf.getvalue(), "image/png", kind
    if kind == "webp":
        im.save(buf, "WEBP", quality=rnd.choice([80, 90, 100]), lossless=rnd.random() < 0.2)
        return buf.getvalue(), "image/webp", kind
    if kind == "mpo":
        im.save(buf, "MPO", save_all=True, append_images=[im.copy()], quality=85)
        return buf.getvalue(), "image/jpeg", kind
    exif = Image.Exif()
    if kind == "jpeg-exif":
        exif[0x0112] = rnd.randint(1, 8)  # orientation
    im.save(buf, "JPEG", quality=rnd.choice([70, 85, 95]), subsampling=rnd.choice([0, 1, 2]), exif=exif,
            progressive=rnd.random() < 0.3)
    return buf.getvalue(), "image/jpeg", kind


def main():
    proc = start()
    same = diff = 0
    try:
        for i in range(PAGES):
            body, ctype, kind = encode(page())
            if len(body) > 4 * 1024 * 1024:
                continue
            rot = rnd.choice(["", "", "", "?rotate=90", "?rotate=180", "?rotate=270"])
            reqs = [("/ocr" + rot, body, ctype)]
            st, ocr = expected("/ocr", body, ctype)
            if st == 200:
                boxes = [[int(min(p[0] for p in l["box"])), int(min(p[1] for p in l["box"])),
                          int(max(p[0] for p in l["box"])) + 1, int(max(p[1] for p in l["box"])) + 1] for l in ocr["lines"]]
                for b in rnd.sample(boxes, min(3, len(boxes))):
                    reqs.append(("/line?box=" + ",".join(map(str, b)), body, ctype))
                if boxes:
                    b = rnd.choice(boxes)
                    r = rnd.choice(boxes)
                    reqs.append((f"/crop?box={b[0]},{b[1]},{b[2]},{b[3]}&box=0,0,{ocr['width']},{min(ocr['height'], 200)}"
                                 f"&redact={r[0]},{r[1]},{r[2]},{r[3]}", body, ctype))
                reqs.append((f"/rotate?rotate={rnd.choice([90, 180, 270])}", body, ctype))
            for path, b, ct in reqs:
                a, z = expected(path, b, ct), call(path, b, ct)
                if a == z:
                    same += 1
                else:
                    diff += 1
                    print(f"DIFF page {i} ({kind}, {len(b)} B) {path.split('?')[0]}: reference {summary(a)} | rust {summary(z)}", flush=True)
            if st == 200:
                print(f"page {i}: {kind} {ocr['width']}x{ocr['height']} {len(ocr['lines'])} lines, {len(reqs)} requests", flush=True)
    finally:
        proc.terminate()
    print(f"{same} identical answers, {diff} different")
    sys.exit(1 if diff else 0)


def summary(r):
    st, b = r
    if isinstance(b, dict) and "lines" in b:
        return f"{st} {b['width']}x{b['height']} {len(b['lines'])} lines {[l['text'] for l in b['lines']][:6]}"
    if isinstance(b, dict) and "crops" in b:
        return f"{st} crops {[c[1] for c in b['crops']]}"
    return f"{st} {b if isinstance(b, dict) else len(b)}"


if __name__ == "__main__":
    main()
