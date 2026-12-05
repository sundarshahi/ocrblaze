# Ground truth for the decode parity test. Runs inside the reference image (Pillow 13.0.0 + cv2 4.10.0.84):
#   docker run --rm --network none -v <dir>:/w ocrblaze-reference python -I /w/gen.py /w/out
# Writes out/manifest.tsv (name, content type, "ok w h" | "status code"), out/corpus/<name> (the upload body),
# out/exp/<name>.bgr (reference.decode()'s BGR pixels before the MAX_SIDE cap), and for the encoders
# out/enc/<name>.{bgr,cv.jpg,cv.png} + out/enc.tsv (name w h). Synthetic content only.
import io, os, struct, sys, zlib
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/opt/reference")
import reference as server  # noqa: E402

out = sys.argv[1]
for d in ("corpus", "exp", "enc"):
    os.makedirs(os.path.join(out, d), exist_ok=True)
rng = np.random.RandomState(20261205)
cases = []


def case(name, body, ctype="image/jpeg"):
    cases.append((name, body, ctype))


def page(w, h, mode="RGB"):
    """Gradient + noise + text: smooth areas, edges and fine detail."""
    y, x = np.mgrid[0:h, 0:w]
    a = np.stack([x * 255 // max(1, w - 1), y * 255 // max(1, h - 1), (x + y) * 127 // max(1, w + h)], -1)
    a = np.clip(a + rng.randint(-40, 41, a.shape), 0, 255).astype(np.uint8)
    im = Image.fromarray(a, "RGB")
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(size=max(8, h // 8))
    for i in range(4):
        d.text((w // 10 + i * 3, h // 6 + i * h // 5), "NEPAL 2081 ID", fill=(i * 60, 20, 200 - i * 40), font=f)
    d.rectangle((w // 3, h // 2, w // 3 + w // 7, h // 2 + h // 9), fill=(250, 250, 0))
    return im.convert(mode) if mode != "RGB" else im


def pil(im, fmt, **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def cvjpg(im, *params):
    ok, b = cv2.imencode(".jpg", np.asarray(im)[:, :, ::-1], list(params))
    assert ok
    return b.tobytes()


def seg(marker, payload):
    return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload


def after_soi(jpg, *segs):
    return jpg[:2] + b"".join(segs) + jpg[2:]


def tiff(entries, endian="<", head=None):
    """A TIFF/EXIF blob with IFD0 = entries [(tag, type, count, payload bytes)] (payload > 4 bytes goes out of line,
    or pass an int offset to point anywhere)."""
    e = endian
    n = len(entries)
    data_at = 8 + 2 + 12 * n + 4
    ifd, extra = struct.pack(e + "H", n), b""
    for tag, typ, count, payload in entries:
        if isinstance(payload, int):
            field = struct.pack(e + "I", payload)
        elif len(payload) <= 4:
            field = payload.ljust(4, b"\0")
        else:
            field = struct.pack(e + "I", data_at + len(extra))
            extra += payload
        ifd += struct.pack(e + "HHI", tag, typ, count) + field
    ifd += struct.pack(e + "I", 0)
    head = head if head is not None else (b"II*\0" if e == "<" else b"MM\0*") + struct.pack(e + "I", 8)
    return head + ifd + extra


def short(v, e="<"):
    return struct.pack(e + "H", v)


def orient_exif(o, e="<"):
    return b"Exif\0\0" + tiff([(0x0112, 3, 1, short(o, e)), (0x011A, 5, 1, struct.pack(e + "II", 72, 1))], e)


# ---------------------------------------------------------------- JPEG
base = page(333, 251)
big = page(1600, 1200)
gray = page(201, 157, "L")
for q, ss in ((90, "4:4:4"), (85, "4:2:2"), (75, "4:2:0")):
    case(f"jpeg_{ss.replace(':', '')}", pil(base, "JPEG", quality=q, subsampling=ss))
case("jpeg_420_prog", pil(base, "JPEG", quality=80, progressive=True))
case("jpeg_444_prog_opt", pil(base, "JPEG", quality=95, subsampling=0, progressive=True, optimize=True))
case("jpeg_big_420", pil(big, "JPEG", quality=88))
case("jpeg_big_prog", pil(big, "JPEG", quality=70, progressive=True))
for name, sf in (("440", cv2.IMWRITE_JPEG_SAMPLING_FACTOR_440), ("411", cv2.IMWRITE_JPEG_SAMPLING_FACTOR_411),
                 ("422", cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422)):
    case(f"jpeg_cv_{name}", cvjpg(base, cv2.IMWRITE_JPEG_QUALITY, 90, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, sf))
case("jpeg_cv_rst", cvjpg(base, cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_RST_INTERVAL, 3))
case("jpeg_cv_prog_rst", cvjpg(page(97, 61), cv2.IMWRITE_JPEG_PROGRESSIVE, 1, cv2.IMWRITE_JPEG_RST_INTERVAL, 1))
case("jpeg_gray", pil(gray, "JPEG", quality=90))
case("jpeg_gray_prog", pil(gray, "JPEG", quality=60, progressive=True))
case("jpeg_odd_17x16", pil(page(17, 16), "JPEG", quality=93))
case("jpeg_odd_1001x19", pil(page(1001, 19), "JPEG", quality=50, subsampling="4:2:0"))
case("jpeg_q100_444", pil(base, "JPEG", quality=100, subsampling=0))
case("jpeg_q5", pil(base, "JPEG", quality=5))
cmyk = pil(page(123, 77, "CMYK"), "JPEG", quality=90)
case("jpeg_cmyk_adobe", cmyk)
i = cmyk.find(b"\xff\xee")
case("jpeg_cmyk_no_adobe", cmyk[:i] + cmyk[i + 2 + struct.unpack(">H", cmyk[i + 2:i + 4])[0]:])
try:
    case("jpeg_keep_rgb", pil(base, "JPEG", quality=90, keep_rgb=True, subsampling=0))
except Exception as e:  # noqa: BLE001
    print("skip keep_rgb:", e)
try:
    case("jpeg_restart_rows", pil(base, "JPEG", quality=90, restart_marker_rows=2))
except Exception as e:  # noqa: BLE001
    print("skip restart_marker_rows:", e)
for o in range(1, 9):
    case(f"jpeg_exif_orient{o}", pil(page(64, 40), "JPEG", quality=90, exif=orient_exif(o)))
    case(f"jpeg_exif_orient{o}_big_endian", after_soi(pil(page(41, 29), "JPEG", quality=90), seg(0xE1, orient_exif(o, ">"))))
case("jpeg_exif_orient6_prog", pil(page(64, 40), "JPEG", progressive=True, exif=orient_exif(6)))
plain = pil(page(48, 32), "JPEG", quality=90)
plain_dpi = pil(page(48, 32), "JPEG", quality=90, dpi=(300, 300))
E = lambda *ent: seg(0xE1, b"Exif\0\0" + tiff(list(ent)))  # noqa: E731
variants = {
    "long": E((0x0112, 4, 1, struct.pack("<I", 6))),
    "sshort": E((0x0112, 8, 1, short(8))),
    "byte": E((0x0112, 1, 1, b"\x06")),
    "undefined": E((0x0112, 7, 1, b"\x06")),
    "ascii": E((0x0112, 2, 2, b"6\0")),
    "rational": E((0x0112, 5, 1, struct.pack("<II", 12, 2))),
    "rational_zero_den": E((0x0112, 5, 1, struct.pack("<II", 6, 0))),
    "double": E((0x0112, 12, 1, struct.pack("<d", 3.0))),
    "float_frac": E((0x0112, 11, 1, struct.pack("<f", 3.5))),
    "count2": E((0x0112, 3, 2, short(6) + short(3))),
    "count3_outofline": E((0x0112, 3, 3, short(8) + short(1) + short(1))),
    "dup_first_wins": E((0x0112, 3, 1, short(3)), (0x0112, 3, 1, short(6))),
    "dup_unsupported_first": E((0x0112, 99, 1, short(3)), (0x0112, 3, 1, short(6))),
    "count0": E((0x0112, 3, 0, b"")),
    "value9": E((0x0112, 3, 1, short(9))),
    "value0": E((0x0112, 3, 1, short(0))),
    "bad_offset_before": E((0x010F, 2, 40, 5000), (0x0112, 3, 1, short(6))),
    "bad_offset_after": E((0x0112, 3, 1, short(6)), (0x010F, 2, 40, 5000)),
    "truncated_ifd": seg(0xE1, b"Exif\0\0" + tiff([(0x0112, 3, 1, short(6)), (0x0110, 2, 2, b"x\0")])[:8 + 2 + 12 + 6]),
    "next_offset_far": seg(0xE1, b"Exif\0\0" + b"II*\0" + struct.pack("<I", 4000)),
    "bad_header": seg(0xE1, b"Exif\0\0" + b"XX*\0" + struct.pack("<I", 8) + b"\0" * 10),
    "short_header": seg(0xE1, b"Exif\0\0II*\0\x08"),
    "bigtiff_header": seg(0xE1, b"Exif\0\0II+\0\x08\0\0\0\0\0"),
    "invalid_mm_header": seg(0xE1, b"Exif\0\0" + tiff([(0x0112, 3, 1, short(6, ">"))], ">", b"MM*\0\0\0\0\x08")),
    "double_prefix": seg(0xE1, b"Exif\0\0" + orient_exif(6)),
    "empty": seg(0xE1, b"Exif\0\0"),
    "split_two_app1": seg(0xE1, orient_exif(6)[:20]) + seg(0xE1, b"Exif\0\0" + orient_exif(6)[20:]),
    "xmp_only": seg(0xE1, b"http://ns.adobe.com/xap/1.0/\0<x:xmpmeta><rdf:Description tiff:Orientation=\"6\"/></x:xmpmeta>"),
    "xmp_element": seg(0xE1, b"http://ns.adobe.com/xap/1.0/\0<tiff:Orientation>3</tiff:Orientation>"),
    "xmp_and_exif": E((0x0112, 3, 1, short(1))) + seg(0xE1, b"http://ns.adobe.com/xap/1.0/\0tiff:Orientation=\"6\""),
    "xmp_and_exif_without_orient": E((0x011A, 5, 1, struct.pack("<II", 72, 1)))
    + seg(0xE1, b"http://ns.adobe.com/xap/1.0/\0tiff:Orientation=\"8\""),
    "bad_header_and_xmp": seg(0xE1, b"Exif\0\0XX") + seg(0xE1, b"http://ns.adobe.com/xap/1.0/\0tiff:Orientation=\"6\""),
}
for k, s in variants.items():
    case(f"jpeg_exif_{k}", after_soi(plain, s))
    case(f"jpeg_exif_{k}_jfif_dpi", after_soi(plain_dpi, s))
# MPO (phone multi-picture JPEG)
mpo = pil(page(160, 120), "MPO", save_all=True, append_images=[page(80, 60)], quality=90)
case("mpo_two_frames", mpo)
case("mpo_declared_png", mpo, "image/png")
case("mpo_exif_orient6", pil(page(160, 120), "MPO", save_all=True, append_images=[page(80, 60)], exif=orient_exif(6)))
# Truncation and junk
j = pil(base, "JPEG", quality=85)
jp = pil(base, "JPEG", quality=85, progressive=True)
case("jpeg_trunc_half", j[: len(j) // 2])
case("jpeg_trunc_no_eoi", j[:-2])
case("jpeg_trunc_1byte_eoi", j[:-1])
case("jpeg_prog_trunc_half", jp[: len(jp) // 2])
case("jpeg_prog_no_eoi", jp[:-2])
case("jpeg_trailing_garbage", j + b"garbage" * 100)
case("jpeg_corrupt_scan", j[:len(j) // 2] + bytes(rng.randint(0, 255, 64).astype(np.uint8)) + j[len(j) // 2 + 64:])
case("jpeg_header_only", j[:j.find(b"\xff\xda")])
case("jpeg_fill_ff", j[:2] + b"\xff\xff\xff" + j[2:])
case("jpeg_junk_between_markers", j[:2] + b"\x00\x01junk" + j[2:])
case("jpeg_bad_marker", j[:2] + b"\xff\x02\x00\x04ab" + j[2:])
case("jpeg_dqt_trailing", after_soi(j, seg(0xDB, b"\x00" + bytes(64) + b"\x01")))
case("jpeg_soi_only", b"\xff\xd8\xff")
case("jpeg_eoi_before_sos", j[:j.find(b"\xff\xda")] + b"\xff\xd9" + j[j.find(b"\xff\xda"):])
case("jpeg_photoshop_res", after_soi(j, seg(0xED, b"Photoshop 3.0\0" + b"8BIM" + short(0x03ED, ">") + b"\0\0"
                                             + struct.pack(">I", 16) + bytes(16))))
case("jpeg_photoshop_bad", after_soi(j, seg(0xED, b"Photoshop 3.0\0" + b"8BIM" + short(0x0404, ">"))))
case("jpeg_icc_short", after_soi(j, seg(0xE2, b"ICC_PROFILE\0\x01")))
case("jpeg_adobe_short", after_soi(j, seg(0xEE, b"Adobe")))
case("jpeg_jfif_short", after_soi(j[:2] + j[2 + 2 + struct.unpack(">H", j[4:6])[0]:], seg(0xE0, b"JFIF\0\x01")))


def sof_only(w, h, n=3):
    comps = b"".join(bytes([i + 1, 0x11, 0]) for i in range(n))
    return b"\xff\xd8" + seg(0xC0, bytes([8]) + struct.pack(">HH", h, w) + bytes([n]) + comps) + b"\xff\xd9"


case("jpeg_hdr_5000x5000", sof_only(5000, 5000))  # > 2 x MAX_PIXELS: Pillow's DecompressionBombError
case("jpeg_hdr_5000x5000_declared_png", sof_only(5000, 5000), "image/png")
case("jpeg_hdr_3000x1600", sof_only(3000, 1600))  # > MAX_PIXELS, < 2x: decode()'s own check
case("jpeg_hdr_3000x1600_declared_png", sof_only(3000, 1600), "image/png")
case("jpeg_hdr_2000x2000_no_scan", sof_only(2000, 2000))
case("jpeg_hdr_w0", sof_only(0, 100))
case("jpeg_hdr_2layers", sof_only(100, 100, 2))
case("jpeg_hdr_12bit", b"\xff\xd8" + seg(0xC0, bytes([12]) + struct.pack(">HH", 50, 50) + b"\x01\x01\x11\x00"))
case("jpeg_15x40", pil(page(15, 40), "JPEG"))
case("jpeg_40x15", pil(page(40, 15), "JPEG"))
case("jpeg_16x16", pil(page(16, 16), "JPEG"))
case("jpeg_orient6_15x40", pil(page(15, 40), "JPEG", exif=orient_exif(6)))  # size check is pre-transpose
case("jpeg_declared_png", j, "image/png")
case("jpeg_declared_webp", j, "image/webp")
case("jpeg_declared_gif", j, "image/gif")

# ---------------------------------------------------------------- PNG (Pillow writer)
p = page(211, 133)
case("png_rgb", pil(p, "PNG"), "image/png")
case("png_rgb_opt", pil(p, "PNG", optimize=True), "image/png")
case("png_rgba", pil(p.convert("RGBA"), "PNG"), "image/png")
case("png_la", pil(p.convert("LA"), "PNG"), "image/png")
case("png_l", pil(p.convert("L"), "PNG"), "image/png")
case("png_1", pil(p.convert("1"), "PNG"), "image/png")
case("png_p", pil(p.convert("P"), "PNG"), "image/png")
case("png_p_adaptive_trns", pil(p.convert("P", palette=Image.Palette.ADAPTIVE, colors=40), "PNG", transparency=3), "image/png")
case("png_p_rgba", pil(p.convert("RGBA").convert("P"), "PNG"), "image/png")
case("png_i16", pil(Image.fromarray(np.asarray(p.convert("L")).astype(np.uint16) * 3), "PNG"), "image/png")
case("png_big", pil(page(1200, 900), "PNG"), "image/png")
case("png_exif_orient6_pillow", pil(page(64, 40), "PNG", exif=orient_exif(6)), "image/png")
case("png_apng", pil(page(64, 40), "PNG", save_all=True, append_images=[page(64, 40), page(64, 40)]), "image/png")
case("png_declared_jpeg", pil(p, "PNG"), "image/jpeg")


# ---------------------------------------------------------------- PNG (hand-written: every colour type/depth)
def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)


def pack_row(s, bd):
    if bd == 16:
        return s.astype(">u2").tobytes()
    if bd == 8:
        return s.astype(np.uint8).tobytes()
    per = 8 // bd
    s = np.concatenate([s, np.zeros((-len(s)) % per, s.dtype)]).reshape(-1, per).astype(np.uint16)
    return bytes((s << (bd * np.arange(per - 1, -1, -1))).sum(1).astype(np.uint8))


def filt(raw, prev, ft, bpp):
    r, pv = np.frombuffer(raw, np.uint8).astype(int), np.frombuffer(prev, np.uint8).astype(int)
    a = np.concatenate([np.zeros(bpp, int), r[:-bpp]]) if len(r) > bpp else np.zeros(len(r), int)
    c = np.concatenate([np.zeros(bpp, int), pv[:-bpp]]) if len(pv) > bpp else np.zeros(len(r), int)
    if ft == 0:
        o = r
    elif ft == 1:
        o = r - a
    elif ft == 2:
        o = r - pv
    elif ft == 3:
        o = r - (a + pv) // 2
    else:
        pa, pb, pc = abs(pv - c), abs(a - c), abs(a + pv - 2 * c)
        o = r - np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, pv, c))
    return bytes([ft]) + (o % 256).astype(np.uint8).tobytes()


ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def raw_stream(samples, bd, ch, interlace, ftypes=(0, 1, 2, 3, 4)):
    bpp = max(1, bd * ch // 8)
    out, k = b"", 0
    passes = ADAM7 if interlace else [(0, 0, 1, 1)]
    for x0, y0, dx, dy in passes:
        sub = samples[y0::dy, x0::dx]
        if sub.shape[0] == 0 or sub.shape[1] == 0:
            continue
        prev = bytes(len(pack_row(sub[0].reshape(-1), bd)))
        for row in sub:
            raw = pack_row(row.reshape(-1), bd)
            out += filt(raw, prev, ftypes[k % len(ftypes)], bpp)
            prev, k = raw, k + 1
    return out


def mkpng(samples, ct, bd, interlace=0, pre=(), post=(), idat_split=None, z=None, iend=True, ihdr=None):
    h, w = samples.shape[:2]
    ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ct]
    zs = zlib.compress(raw_stream(samples, bd, ch, interlace), 9) if z is None else z
    parts = [chunk(b"IHDR", ihdr or struct.pack(">IIBBBBB", w, h, bd, ct, 0, 0, interlace))] + list(pre)
    n = idat_split or len(zs) or 1
    parts += [chunk(b"IDAT", zs[i:i + n]) for i in range(0, max(1, len(zs)), n)]
    parts += list(post) + ([chunk(b"IEND", b"")] if iend else [])
    return b"\x89PNG\r\n\x1a\n" + b"".join(parts)


def samples(w, h, ch, bd):
    m = (1 << bd) - 1
    y, x = np.mgrid[0:h, 0:w]
    base = (x * 7 + y * 13) % (m + 1)
    a = np.stack([(base + i * (m // 3 + 1)) % (m + 1) for i in range(ch)], -1)
    noise = rng.randint(0, m + 1, a.shape)
    a = np.where(rng.rand(*a.shape) < 0.3, noise, a)
    if bd == 16:  # mix small values (< 256) in: Pillow's I;16 -> RGB keeps them
        a = np.where(rng.rand(*a.shape) < 0.4, a % 300, a)
    return a.astype(np.uint16 if bd == 16 else np.uint8)


W, H = 37, 23
for ct, depths in ((0, (1, 2, 4, 8, 16)), (2, (8, 16)), (3, (1, 2, 4, 8)), (4, (8, 16)), (6, (8, 16))):
    ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ct]
    for bd in depths:
        for il in (0, 1):
            s = samples(W, H, ch, bd)
            pre = [chunk(b"PLTE", bytes(rng.randint(0, 256, 3 * (1 << bd)).astype(np.uint8)))] if ct == 3 else []
            case(f"png_ct{ct}_bd{bd}_il{il}", mkpng(s, ct, bd, il, pre=pre), "image/png")
s8 = samples(W, H, 1, 8)
pal = lambda n: chunk(b"PLTE", bytes(rng.randint(0, 256, 3 * n).astype(np.uint8)))  # noqa: E731
case("png_p_short_palette", mkpng(s8, 3, 8, pre=[pal(10)]), "image/png")  # indices past the palette
case("png_p_no_palette", mkpng(s8, 3, 8), "image/png")
case("png_p_trns_bytes", mkpng(s8, 3, 8, pre=[pal(256), chunk(b"tRNS", bytes(range(0, 200)))]), "image/png")
case("png_p_trns_single", mkpng(s8, 3, 8, pre=[pal(256), chunk(b"tRNS", b"\xff\xff\x00\xff")]), "image/png")
case("png_p_palette_too_long", mkpng(s8, 3, 8, pre=[chunk(b"PLTE", bytes(3 * 300))]), "image/png")
case("png_l_trns", mkpng(s8, 0, 8, pre=[chunk(b"tRNS", short(77, ">"))]), "image/png")
case("png_l_trns_300", mkpng(s8, 0, 8, pre=[chunk(b"tRNS", short(300, ">"))]), "image/png")
case("png_l_trns_short", mkpng(s8, 0, 8, pre=[chunk(b"tRNS", b"\x01")]), "image/png")
case("png_rgb16_trns", mkpng(samples(W, H, 3, 16), 2, 16, pre=[chunk(b"tRNS", struct.pack(">3H", 65535, 3, 300))]), "image/png")
case("png_rgb8_trns", mkpng(samples(W, H, 3, 8), 2, 8, pre=[chunk(b"tRNS", struct.pack(">3H", 1, 2, 3))]), "image/png")
case("png_i16_trns", mkpng(samples(W, H, 1, 16), 0, 16, pre=[chunk(b"tRNS", short(5, ">"))]), "image/png")
case("png_1bit_trns", mkpng(samples(W, H, 1, 1), 0, 1, pre=[chunk(b"tRNS", short(1, ">"))]), "image/png")
rgb = samples(64, 40, 3, 8)
good = mkpng(rgb, 2, 8)
tx = lambda k, v: chunk(b"tEXt", k + b"\0" + v)  # noqa: E731
for o in (3, 6, 8):
    case(f"png_exif_chunk_orient{o}", mkpng(rgb, 2, 8, pre=[chunk(b"eXIf", orient_exif(o)[6:])]), "image/png")
case("png_exif_after_idat", mkpng(rgb, 2, 8, post=[chunk(b"eXIf", orient_exif(6)[6:])]), "image/png")
case("png_exif_bad_header", mkpng(rgb, 2, 8, pre=[chunk(b"eXIf", b"XX*\0\0\0\0\x08")]), "image/png")
case("png_text_exif_key", mkpng(rgb, 2, 8, pre=[tx(b"exif", orient_exif(8))]), "image/png")
hexd = orient_exif(6).hex()
case("png_raw_profile_exif", mkpng(rgb, 2, 8, pre=[tx(b"Raw profile type exif", f"\nexif\n{len(hexd) // 2:8}\n{hexd}\n".encode())]), "image/png")
case("png_raw_profile_bad_hex", mkpng(rgb, 2, 8, pre=[tx(b"Raw profile type exif", b"\nexif\n 8\nzz\n")]), "image/png")
xmp = b'<x:xmpmeta><rdf:Description tiff:Orientation="6"/></x:xmpmeta>'
case("png_itxt_xmp", mkpng(rgb, 2, 8, pre=[chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + xmp)]), "image/png")
case("png_itxt_xmp_z", mkpng(rgb, 2, 8, post=[chunk(b"iTXt", b"XML:com.adobe.xmp\0\1\0\0\0" + zlib.compress(xmp))]), "image/png")
case("png_text_xmp", mkpng(rgb, 2, 8, pre=[tx(b"XML:com.adobe.xmp", b"<tiff:Orientation>8</tiff:Orientation>")]), "image/png")
case("png_ztxt_xmp", mkpng(rgb, 2, 8, pre=[chunk(b"zTXt", b"XML:com.adobe.xmp\0\0" + zlib.compress(b'tiff:Orientation="3"'))]), "image/png")
case("png_ztxt_bad_method", mkpng(rgb, 2, 8, pre=[chunk(b"zTXt", b"k\0\1abc")]), "image/png")
case("png_ztxt_bad_method_after", mkpng(rgb, 2, 8, post=[chunk(b"zTXt", b"k\0\1abc")]), "image/png")
case("png_ztxt_bad_zlib", mkpng(rgb, 2, 8, pre=[chunk(b"zTXt", b"k\0\0notzlib")]), "image/png")
case("png_gama_short", mkpng(rgb, 2, 8, pre=[chunk(b"gAMA", b"\0\0")]), "image/png")
case("png_gama_short_after", mkpng(rgb, 2, 8, post=[chunk(b"gAMA", b"\0\0")]), "image/png")
case("png_phys_chrm_srgb", mkpng(rgb, 2, 8, pre=[chunk(b"pHYs", bytes(9)), chunk(b"cHRM", bytes(32)), chunk(b"sRGB", b"\0"),
                                                     chunk(b"gAMA", bytes(4)), chunk(b"iCCP", b"icc\0\0" + zlib.compress(b"x"))]), "image/png")
case("png_iccp_bad_method", mkpng(rgb, 2, 8, pre=[chunk(b"iCCP", b"icc\0\1xx")]), "image/png")
case("png_unknown_chunks", mkpng(rgb, 2, 8, pre=[chunk(b"prVt", b"abc")], post=[chunk(b"zzZz", b"q")]), "image/png")
bad_crc = lambda c: c[:-1] + bytes([c[-1] ^ 1])  # noqa: E731
case("png_bad_crc_before_idat", mkpng(rgb, 2, 8, pre=[bad_crc(tx(b"a", b"b"))]), "image/png")
case("png_bad_crc_after_idat", mkpng(rgb, 2, 8, post=[bad_crc(tx(b"a", b"b"))]), "image/png")
case("png_bad_crc_ihdr", bad_crc(good[:33]) + good[33:], "image/png")
gi = good.find(b"IDAT") - 4
case("png_bad_crc_idat", good[:gi] + bad_crc(good[gi:gi + 12 + struct.unpack(">I", good[gi:gi + 4])[0]])
     + good[gi + 12 + struct.unpack(">I", good[gi:gi + 4])[0]:], "image/png")
case("png_idat_split_7", mkpng(rgb, 2, 8, idat_split=7), "image/png")
case("png_big_idat_split", mkpng(samples(700, 500, 3, 8), 2, 8, idat_split=50000), "image/png")
zs = zlib.compress(raw_stream(rgb, 8, 3, 0), 9)
case("png_empty_idat_between", mkpng(rgb, 2, 8, z=b"", post=[]).replace(chunk(b"IDAT", b""), chunk(b"IDAT", zs[:10]) + chunk(b"IDAT", b"")
                                                                          + chunk(b"IDAT", zs[10:])), "image/png")
rows = raw_stream(rgb, 8, 3, 0, (1,))
rowlen = 1 + 64 * 3
case("png_zlib_ends_at_row_20", mkpng(rgb, 2, 8, z=zlib.compress(rows[:rowlen * 20])), "image/png")
case("png_zlib_ends_mid_row", mkpng(rgb, 2, 8, z=zlib.compress(rows[:rowlen * 20 + 50])), "image/png")
case("png_zlib_extra_rows", mkpng(rgb, 2, 8, z=zlib.compress(rows + rows[:rowlen * 3])), "image/png")
case("png_zlib_bad_adler", mkpng(rgb, 2, 8, z=zs[:-1] + bytes([zs[-1] ^ 0xFF])), "image/png")
case("png_zlib_corrupt", mkpng(rgb, 2, 8, z=zs[:30] + b"\xff" * 20 + zs[50:]), "image/png")
case("png_filter_5", mkpng(rgb, 2, 8, z=zlib.compress(b"\x05" + rows[1:])), "image/png")
case("png_trunc_in_idat", good[: gi + 100], "image/png")
case("png_trunc_after_idat", good[:-12], "image/png")
case("png_trunc_mid_trailing_text", mkpng(rgb, 2, 8, post=[tx(b"k", b"v" * 50)], iend=False)[:-20], "image/png")
case("png_trailing_garbage", good + b"junk" * 10, "image/png")
case("png_no_iend", mkpng(rgb, 2, 8, iend=False), "image/png")
case("png_iend_before_idat", good[:33] + chunk(b"IEND", b"") + good[33:], "image/png")
case("png_no_ihdr", b"\x89PNG\r\n\x1a\n" + good[33:], "image/png")
case("png_ihdr_short", mkpng(rgb, 2, 8, ihdr=b"\0\0\0\x40\0\0\0\x28\x08"), "image/png")
case("png_bad_bitdepth", mkpng(rgb, 2, 8, ihdr=struct.pack(">IIBBBBB", 64, 40, 7, 2, 0, 0, 0)), "image/png")
case("png_filter_method_1", mkpng(rgb, 2, 8, ihdr=struct.pack(">IIBBBBB", 64, 40, 8, 2, 0, 1, 0)), "image/png")
case("png_interlace_2", mkpng(rgb, 2, 8, 1, ihdr=struct.pack(">IIBBBBB", 64, 40, 8, 2, 0, 0, 2)), "image/png")
case("png_bad_chunk_name", good[:33] + b"\0\0\0\x01a-cd\0" + b"\0" * 4 + good[33:], "image/png")
case("png_signature_only", b"\x89PNG\r\n\x1a\n", "image/png")
case("png_hdr_huge", mkpng(rgb, 2, 8, ihdr=struct.pack(">IIBBBBB", 100000, 100000, 8, 2, 0, 0, 0)), "image/png")
case("png_hdr_2200x2100", mkpng(rgb, 2, 8, ihdr=struct.pack(">IIBBBBB", 2200, 2100, 8, 2, 0, 0, 0)), "image/png")
case("png_hdr_w0", mkpng(rgb, 2, 8, ihdr=struct.pack(">IIBBBBB", 0, 40, 8, 2, 0, 0, 0)), "image/png")
case("png_15x16", mkpng(samples(15, 16, 3, 8), 2, 8), "image/png")
case("png_16x16_il", mkpng(samples(16, 16, 3, 8), 2, 8, 1), "image/png")
case("png_hdr_bigger_than_data", mkpng(rgb, 2, 8, ihdr=struct.pack(">IIBBBBB", 64, 80, 8, 2, 0, 0, 0)), "image/png")

# ---------------------------------------------------------------- WebP
w = page(301, 203)
case("webp_lossy", pil(w, "WEBP", quality=80), "image/webp")
case("webp_lossy_q100_m6", pil(w, "WEBP", quality=100, method=6), "image/webp")
case("webp_lossless", pil(w, "WEBP", lossless=True), "image/webp")
wa = w.convert("RGBA")
wa.putalpha(Image.fromarray((np.mgrid[0:203, 0:301][1] % 256).astype(np.uint8)))
case("webp_lossy_alpha", pil(wa, "WEBP", quality=75), "image/webp")
case("webp_lossless_alpha", pil(wa, "WEBP", lossless=True), "image/webp")
case("webp_lossless_alpha_exact", pil(wa, "WEBP", lossless=True, exact=True), "image/webp")
case("webp_big", pil(page(1500, 1100), "WEBP", quality=85), "image/webp")
case("webp_odd_17x33", pil(page(17, 33), "WEBP", quality=60), "image/webp")
for o in (3, 6, 8):
    case(f"webp_exif_orient{o}", pil(page(64, 40), "WEBP", quality=90, exif=orient_exif(o)), "image/webp")
case("webp_xmp_orient6", pil(page(64, 40), "WEBP", quality=90, xmp=xmp), "image/webp")
case("webp_anim", pil(page(64, 40), "WEBP", save_all=True, append_images=[page(64, 40)], duration=100), "image/webp")
wl = pil(w, "WEBP", quality=80)
case("webp_trunc_half", wl[: len(wl) // 2], "image/webp")
case("webp_trunc_header", wl[:30], "image/webp")
case("webp_declared_png", wl, "image/png")
case("webp_vp8x_huge", b"RIFF" + struct.pack("<I", 22) + b"WEBPVP8X" + struct.pack("<I", 10) + b"\0" * 4
     + (15999).to_bytes(3, "little") + (15999).to_bytes(3, "little"), "image/webp")
case("webp_vp8x_huge_declared_jpeg", cases[-1][1], "image/jpeg")
case("webp_unknown_chunk", b"RIFF" + struct.pack("<I", 12) + b"WEBPABCD" + b"\0" * 4, "image/webp")
case("webp_15x40", pil(page(15, 40), "WEBP"), "image/webp")

# ---------------------------------------------------------------- other formats and garbage
case("gif_declared_png", pil(page(40, 40).convert("P"), "GIF"), "image/png")
case("bmp_declared_jpeg", pil(page(40, 40), "BMP"), "image/jpeg")
case("tiff_declared_webp", pil(page(40, 40), "TIFF"), "image/webp")
case("empty", b"")
case("garbage", bytes(rng.randint(0, 256, 500).astype(np.uint8)), "image/png")
case("text", b"hello world, not an image\n", "image/webp")

# ---------------------------------------------------------------- expected outputs
with open(os.path.join(out, "manifest.tsv"), "w") as m:
    for name, body, ctype in cases:
        with open(os.path.join(out, "corpus", name), "wb") as f:
            f.write(body)
        try:
            bgr = server.decode(body, ctype, max_side=10**6)  # before the downscale: the part decode.rs owns
        except server.OcrError as e:
            m.write(f"{name}\t{ctype}\t{e.status}\t{e.code}\n")
            continue
        h, w_ = bgr.shape[:2]
        m.write(f"{name}\t{ctype}\tok\t{w_}\t{h}\n")
        with open(os.path.join(out, "exp", name + ".bgr"), "wb") as f:
            f.write(np.ascontiguousarray(bgr).tobytes())

# Encoders: cv2.imencode on a few shapes (odd sizes, smooth, noisy, text)
with open(os.path.join(out, "enc.tsv"), "w") as m:
    srcs = {"page_333x251": np.asarray(base)[:, :, ::-1], "page_1600x1200": np.asarray(big)[:, :, ::-1],
            "noise_97x61": rng.randint(0, 256, (61, 97, 3)).astype(np.uint8),
            "flat_16x16": np.full((16, 16, 3), 200, np.uint8), "odd_1x1": np.array([[[1, 2, 3]]], np.uint8),
            "strip_640x37": np.asarray(page(640, 37))[:, :, ::-1], "tall_9x701": np.asarray(page(9, 701))[:, :, ::-1]}
    for name, a in srcs.items():
        a = np.ascontiguousarray(a)
        h, w_ = a.shape[:2]
        m.write(f"{name}\t{w_}\t{h}\n")
        with open(os.path.join(out, "enc", name + ".bgr"), "wb") as f:
            f.write(a.tobytes())
        for ext, params in ((".jpg", [cv2.IMWRITE_JPEG_QUALITY, server.ROTATED_JPEG_QUALITY]), (".png", [])):
            ok, b = cv2.imencode(ext, a, params)
            with open(os.path.join(out, "enc", name + ".cv" + ext), "wb") as f:
                f.write(b.tobytes())
print(len(cases), "cases")
