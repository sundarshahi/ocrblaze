//! The OCR service's page decoding, pixel-for-pixel what the Python reference's `decode()` gets from Pillow 13.0.0 up to and
//! including the BGR flip (before the MAX_SIDE cap and the rotation), plus its two cv2 encoders.
//!
//! JPEG and WebP pixels come from the libjpeg-turbo / libwebp builds bundled in the Pillow 13.0.0 wheel (dlopen'ed
//! from `OCRBLAZE_IMAGE_LIBS`, default `/opt/ocrblaze/image-libs`), called the way Pillow calls them. What Pillow does in Python
//! or in its own C (marker/chunk parsing, the checks that decide 400 vs 415, PNG inflate + unfiltering, EXIF
//! orientation, `convert("RGB")`) is ported here. parity/run.sh checks it against the reference image.
use miniz_oxide::inflate::core::{decompress, inflate_flags as zf, DecompressorOxide};
use miniz_oxide::inflate::TINFLStatus;
use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void, CStr, CString};
use std::sync::OnceLock;

pub use crate::Img; // HWC pixels; `decode` gives c = 3, BGR

pub type Error = (u16, &'static str);
const BAD_IMAGE: Error = (400, "bad_image");
const BAD_DIMENSIONS: Error = (400, "bad_dimensions");
const TYPE_MISMATCH: Error = (415, "type_mismatch");
const TOO_LARGE: Error = (413, "too_large");
const INTERNAL: Error = (500, "internal");

extern "C" {
    fn shim_load(jpeg: *const c_char, webpdemux: *const c_char) -> *const c_char;
    fn shim_free(p: *mut c_void);
    fn shim_jpeg_decode(buf: *const u8, len: usize, space: c_int, w: c_int, h: c_int, px: c_int, out: *mut u8)
        -> c_int;
    fn shim_jpeg_encode_bgr(
        bgr: *const u8,
        w: c_int,
        h: c_int,
        q: c_int,
        out: *mut *mut u8,
        len: *mut c_ulong,
    ) -> c_int;
    fn shim_webp_open(buf: *const u8, len: usize, w: *mut c_uint, h: *mut c_uint) -> *mut c_void;
    fn shim_webp_chunk(dec: *mut c_void, fourcc: *const c_char, len: *mut usize) -> *const u8;
    fn shim_webp_frame(dec: *mut c_void, out: *mut u8, len: usize) -> c_int;
    fn shim_webp_still_rgb(dec: *mut c_void, out: *mut u8, w: c_int, h: c_int) -> c_int;
    fn shim_webp_close(dec: *mut c_void);
}

static LIBS: OnceLock<Result<(), String>> = OnceLock::new();

/// Loads libjpeg and libwebpdemux (which pulls in the libwebp + libsharpyuv beside it) from `dir`: the wheel's
/// `pillow.libs` (Linux) or `PIL/.dylibs` (macOS). The first call wins; `decode` makes it with `$OCRBLAZE_IMAGE_LIBS`.
pub fn init(dir: &str) -> Result<(), String> {
    LIBS.get_or_init(|| {
        let find = |pre: &str| -> Result<CString, String> {
            let names = std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))?;
            let hit = names.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).find(|n| {
                n.strip_prefix(pre).is_some_and(|r| r.starts_with(['-', '.']))
                    && (n.contains(".so") || n.ends_with(".dylib"))
            });
            let n = hit.ok_or(format!("no {pre} in {dir}"))?;
            Ok(CString::new(format!("{dir}/{n}")).unwrap())
        };
        let (j, w) = (find("libjpeg")?, find("libwebpdemux")?);
        let e = unsafe { shim_load(j.as_ptr(), w.as_ptr()) };
        if e.is_null() {
            Ok(())
        } else {
            Err(unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned())
        }
    })
    .clone()
}

fn libs() -> bool {
    LIBS.get().map_or_else(
        || init(&std::env::var("OCRBLAZE_IMAGE_LIBS").unwrap_or("/opt/ocrblaze/image-libs".into())).is_ok(),
        |r| r.is_ok(),
    )
}

// ------------------------------------------------------------------------------------------------ decode()

/// `server.decode(body, content_type)` up to the BGR array. `max_pixels` is OCRBLAZE_MAX_PIXELS (decode() also sets it as
/// Pillow's MAX_IMAGE_PIXELS, so past 2x it Image.open raises DecompressionBombError).
pub fn decode(body: &[u8], content_type: &str, max_pixels: u64) -> Result<Img, Error> {
    let (rgb, w, h, o) = load(body, content_type, max_pixels, 0)?;
    Ok(transpose_bgr(rgb, w, h, o))
}

/// decode(), then a long side over `max_side` brought down to it as the server does (`cv2.resize`, INTER_AREA): the
/// same bytes as `resize_area(&decode(..), ..)` without the turned full-size copy, since the resize reads each turned
/// row straight from the decoded pixels. A 40 MP photo is held once, 3 bytes a pixel. A picture whose decode would
/// hold more than `max_decode` bytes (0: no limit; decode_bytes) is refused with 413 too_large before it starts.
pub fn decode_fit(
    body: &[u8],
    content_type: &str,
    max_pixels: u64,
    max_side: usize,
    max_decode: u64,
) -> Result<Img, Error> {
    let (rgb, w, h, o) = load(body, content_type, max_pixels, max_decode)?;
    let (ow, oh) = if matches!(o, Some(5..=8)) { (h, w) } else { (w, h) };
    if ow.max(oh) <= max_side {
        return Ok(transpose_bgr(rgb, w, h, o));
    }
    let f = max_side as f64 / ow.max(oh) as f64;
    let (dw, dh) = ((ow as f64 * f) as usize, (oh as f64 * f) as usize);
    // A side that rounds to no pixels leaves nothing to read (cv2.resize to 0 raises).
    if dw == 0 || dh == 0 {
        return Err(BAD_DIMENSIONS);
    }
    Ok(crate::cvimg::resize_area_rows(ow, oh, 3, dw, dh, |y, row| turned_row(&rgb, w, h, o, y, row)))
}

/// Everything decode() does before turning: the checks, then the pixels as RGB, their size and the EXIF orientation.
fn load(
    body: &[u8],
    content_type: &str,
    max_pixels: u64,
    max_decode: u64,
) -> Result<(Vec<u8>, usize, usize, Option<u8>), Error> {
    if !libs() {
        return Err(INTERNAL);
    }
    let bomb = |w: u64, h: u64| w.max(1).saturating_mul(h.max(1)) > max_pixels.saturating_mul(2);
    // Image.open: identify (any failure: bad_image), then the bomb check, all before decode()'s own checks
    let src = open(body, &bomb)?;
    let (w, h) = match &src {
        Src::Jpeg(j) => (j.w as u64, j.h as u64),
        Src::Png(p) => (p.w as u64, p.h as u64),
        Src::Webp(d) => (d.w as u64, d.h as u64),
        Src::Other => (0, 0),
    };
    if bomb(w, h) && !matches!(src, Src::Other) {
        return Err(BAD_DIMENSIONS);
    }
    let fmt_ok = match content_type {
        "image/jpeg" => matches!(src, Src::Jpeg(_)), // JPEG or MPO: an MPO's frame 0 is the JPEG it starts with
        "image/png" => matches!(src, Src::Png(_)),
        "image/webp" => matches!(src, Src::Webp(_)),
        _ => return Err(BAD_IMAGE), // TYPES[content_type] raises KeyError inside decode()'s try
    };
    if !fmt_ok {
        return Err(TYPE_MISMATCH);
    }
    if w < 16 || h < 16 || w * h > max_pixels {
        return Err(BAD_DIMENSIONS);
    }
    if max_decode > 0 && decode_bytes(&src, body, w * h) > max_decode {
        return Err(TOO_LARGE);
    }
    // ImageOps.exif_transpose (load, getexif, transpose), then convert("RGB") (folded into each load)
    let (rgb, orientation) = match src {
        Src::Jpeg(j) => j.load(body)?,
        Src::Png(p) => p.load()?,
        Src::Webp(d) => d.load()?,
        Src::Other => unreachable!(),
    };
    Ok((rgb, w as usize, h as usize, orientation))
}

/// What decoding holds at its peak, by the pixel: the RGB pixels (a CMYK JPEG's 4 bytes first), and for WebP libwebp's
/// own full-size buffers: lossless 4 (ARGB), alpha 5 (its plane, then a lossless decode of it), an animation its two
/// RGBA canvases and our RGBA copy. A JPEG in more than one scan adds its coefficients (Jpeg::coefficient_bytes).
/// Measured at 40 MP (cgroup peak less the idle server): JPEG 3.0, lossless WebP 6.9, alpha WebP 7.7 bytes a pixel.
fn decode_bytes(src: &Src, body: &[u8], pixels: u64) -> u64 {
    let per = match src {
        Src::Jpeg(j) => {
            let per = if j.layers == 4 { 4 } else { 3 };
            return pixels.saturating_mul(per).saturating_add(j.coefficient_bytes(pixels));
        }
        Src::Webp(_) => {
            let has = |c: &[u8]| riff_chunks(body).any(|k| k == c);
            if has(b"ANIM") {
                16
            } else {
                3 + if has(b"VP8L") { 4 } else { 0 } + if has(b"ALPH") { 5 } else { 0 }
            }
        }
        _ => 3,
    };
    pixels.saturating_mul(per)
}

/// A RIFF file's top-level chunk names.
fn riff_chunks(b: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut at = 12;
    std::iter::from_fn(move || {
        let head = b.get(at..at + 8)?;
        at += 8 + ((u32le(&head[4..]) as usize + 1) & !1);
        Some(&head[..4])
    })
}

enum Src<'a> {
    Jpeg(Jpeg),
    Png(Png<'a>),
    Webp(Webp),
    Other, // a format Pillow opens that no declared type allows: 415
}

fn open<'a>(b: &'a [u8], bomb: &dyn Fn(u64, u64) -> bool) -> Result<Src<'a>, Error> {
    if b.starts_with(b"\xff\xd8\xff") {
        return Jpeg::open(b).map(Src::Jpeg).ok_or(BAD_IMAGE);
    }
    if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Png::open(b).map(Src::Png).ok_or(BAD_IMAGE);
    }
    if b.len() >= 16
        && &b[..4] == b"RIFF"
        && &b[8..12] == b"WEBP"
        && [&b"VP8 "[..], b"VP8X", b"VP8L"].contains(&&b[12..16])
    {
        return Webp::open(b, bomb).map(Src::Webp);
    }
    // ponytail: GIF/BMP/TIFF signatures only. Pillow's ~40 other plugins (some without a magic check, so they can
    // claim garbage) are not mirrored: anything else answers bad_image, and these skip the bomb check.
    let bmp = b.len() >= 18 && &b[..2] == b"BM" && [12, 40, 52, 56, 64, 108, 124].contains(&u32le(&b[14..]));
    if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") || b.starts_with(b"II*\0") || b.starts_with(b"MM\0*") || bmp
    {
        return Ok(Src::Other);
    }
    Err(BAD_IMAGE)
}

/// ImageOps.exif_transpose's 8 transposes, written straight into BGR; no orientation flips the pixels in place.
fn transpose_bgr(mut rgb: Vec<u8>, w: usize, h: usize, o: Option<u8>) -> Img {
    if !matches!(o, Some(2..=8)) {
        rgb.chunks_exact_mut(3).for_each(|p| p.swap(0, 2));
        return Img { w, h, c: 3, d: rgb };
    }
    let (ow, oh) = if matches!(o, Some(5..=8)) { (h, w) } else { (w, h) };
    let mut d = vec![0u8; ow * oh * 3];
    for (y, row) in d.chunks_exact_mut(ow * 3).enumerate() {
        turned_row(&rgb, w, h, o, y, row);
    }
    Img { w: ow, h: oh, c: 3, d }
}

/// Row `y` of the turned image, BGR.
fn turned_row(rgb: &[u8], w: usize, h: usize, o: Option<u8>, y: usize, row: &mut [u8]) {
    for (x, t) in row.chunks_exact_mut(3).enumerate() {
        let (sx, sy) = match o {
            Some(2) => (w - 1 - x, y),         // FLIP_LEFT_RIGHT
            Some(3) => (w - 1 - x, h - 1 - y), // ROTATE_180
            Some(4) => (x, h - 1 - y),         // FLIP_TOP_BOTTOM
            Some(5) => (y, x),                 // TRANSPOSE
            Some(6) => (y, h - 1 - x),         // ROTATE_270
            Some(7) => (w - 1 - y, h - 1 - x), // TRANSVERSE
            Some(8) => (w - 1 - y, x),         // ROTATE_90
            _ => (x, y),
        };
        let s = (sy * w + sx) * 3;
        t.copy_from_slice(&[rgb[s + 2], rgb[s + 1], rgb[s]]);
    }
}

/// `n` pixels of `from` bytes (1 or 2) widened in place to 3 bytes each, last pixel first, so no source byte is
/// written before it is read.
fn widen(mut v: Vec<u8>, from: usize, f: impl Fn(&[u8]) -> [u8; 3]) -> Vec<u8> {
    let n = v.len() / from;
    v.resize(n * 3, 0);
    let mut s = [0u8; 2];
    for i in (0..n).rev() {
        s[..from].copy_from_slice(&v[i * from..(i + 1) * from]);
        v[3 * i..3 * i + 3].copy_from_slice(&f(&s[..from]));
    }
    v
}

/// 4-byte pixels narrowed in place to 3 bytes each, first pixel first.
fn narrow4(mut v: Vec<u8>, f: impl Fn([u8; 4]) -> [u8; 3]) -> Vec<u8> {
    let n = v.len() / 4;
    for i in 0..n {
        let p = [v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]];
        v[3 * i..3 * i + 3].copy_from_slice(&f(p));
    }
    v.truncate(n * 3);
    v.shrink_to_fit();
    v
}

fn u16be(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}
fn u32be(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}
fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

// ------------------------------------------------------------------------------------------------ EXIF / XMP

/// Image.getexif()'s Orientation as exif_transpose uses it: Ok(Some(1..=8)), Ok(None) = leave as is, Err = Exif.load
/// raised (bad TIFF header). The XMP is searched only when the EXIF has no Orientation tag at all.
fn orientation(exif: Option<&[u8]>, xmp: Option<&[u8]>) -> Result<Option<u8>, ()> {
    match exif.map(exif_orientation).transpose()?.flatten() {
        Some(v) => Ok(v),
        None => Ok(xmp.and_then(xmp_orientation)),
    }
}

/// Exif.load + IFD0 tag 274. Ok(None) = no tag; Ok(Some(None)) = a value that is none of 1..=8.
fn exif_orientation(data: &[u8]) -> Result<Option<Option<u8>>, ()> {
    let mut d = data;
    for _ in 0..2 {
        d = d.strip_prefix(b"Exif\0\0").unwrap_or(d);
    }
    if d.is_empty() {
        return Ok(None);
    }
    // ImageFileDirectory_v2(head): one of PREFIXES, a full 8-byte head, not BigTIFF (that unpacks past the head)
    let prefixes: [&[u8]; 6] = [b"MM\0*", b"II*\0", b"MM*\0", b"II\0*", b"MM\0+", b"II+\0"];
    if d.len() < 8 || !prefixes.contains(&&d[..4]) || d[2] == 43 {
        return Err(());
    }
    let be = &d[..2] == b"MM";
    let u16_ = |b: &[u8]| {
        if be {
            u16be(b)
        } else {
            u16::from_le_bytes([b[0], b[1]])
        }
    };
    let u32_ = |b: &[u8]| if be { u32be(b) } else { u32le(b) };
    // ImageFileDirectory_v2.load: a short read ends the IFD quietly, keeping the tags read so far
    let p = u32_(&d[4..8]) as usize;
    let Some(cnt) = d.get(p..p.saturating_add(2)) else {
        return Ok(None);
    };
    let (mut seen, mut total, mut found) = (std::collections::HashSet::new(), 0u64, None);
    for e in (0..u16_(cnt) as usize).map_while(|i| d.get(p + 2 + 12 * i..p + 14 + 12 * i)) {
        let (tag, typ, count) = (u16_(e), u16_(&e[2..]), u32_(&e[4..]) as u64);
        if seen.contains(&tag) {
            continue;
        }
        let unit = match typ {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 | 16 => 8,
            _ => continue, // unsupported type
        };
        let size = count * unit;
        let v: &[u8] = if size > 4 {
            total += size;
            if total > d.len() as u64 {
                continue; // "Tag data larger than file"
            }
            let off = u32_(&e[8..]) as usize;
            match d.get(off..off + size as usize) {
                Some(v) => v,
                None => break, // _safe_read's OSError, caught by load()
            }
        } else {
            &e[8..8 + size as usize]
        };
        if v.is_empty() {
            continue;
        }
        seen.insert(tag);
        if tag == 0x0112 {
            found = Some(tiff_first_int(v, typ, be));
        }
    }
    Ok(found)
}

/// The first value of a one-entry tag (Pillow keeps values[0]), if it equals one of 1..=8 as a Python dict key.
fn tiff_first_int(v: &[u8], typ: u16, be: bool) -> Option<u8> {
    let u = |b: &[u8]| -> u64 {
        if be {
            b.iter().fold(0, |a, &x| a << 8 | x as u64)
        } else {
            b.iter().rev().fold(0, |a, &x| a << 8 | x as u64)
        }
    };
    let x: f64 = match typ {
        3 => u(&v[..2]) as f64,
        4 | 13 => u(&v[..4]) as f64,
        16 => u(&v[..8]) as f64,
        6 => v[0] as i8 as f64,
        8 => u(&v[..2]) as u16 as i16 as f64,
        9 => u(&v[..4]) as u32 as i32 as f64,
        11 => f32::from_bits(u(&v[..4]) as u32) as f64,
        12 => f64::from_bits(u(&v[..8])),
        5 | 10 => {
            let (n, d) = (u(&v[..4]) as u32, u(&v[4..8]) as u32);
            let (n, d) = if typ == 5 { (n as i64, d as i64) } else { (n as i32 as i64, d as i32 as i64) };
            if d == 0 || n % d != 0 {
                return None; // IFDRational(n, 0) is NaN; a fraction matches no int
            }
            (n / d) as f64
        }
        _ => return None, // BYTE / UNDEFINED hold bytes, ASCII a str
    };
    (x.fract() == 0.0 && (1.0..=8.0).contains(&x)).then_some(x as u8)
}

/// getexif's XMP fallback: re.search(r'tiff:Orientation(="|>)([0-9])').
fn xmp_orientation(x: &[u8]) -> Option<u8> {
    let k = b"tiff:Orientation";
    let m = (0..x.len()).filter(|&i| x[i..].starts_with(k)).find_map(|i| {
        let r = &x[i + k.len()..];
        let r = r.strip_prefix(b"=\"").or_else(|| r.strip_prefix(b">"))?;
        r.first().filter(|c| c.is_ascii_digit()).map(|c| c - b'0')
    });
    m.filter(|v| (1..=8).contains(v))
}

// ------------------------------------------------------------------------------------------------ JPEG

struct Jpeg {
    w: u32,
    h: u32,
    layers: u8,
    exif: Option<Vec<u8>>,
    xmp: Option<Vec<u8>>,
    dpi: bool,
    scan: bool,
    progressive: bool,
    multi_scan: bool, // libjpeg's has_multiple_scans: progressive, or a first scan without every component
    samples: (u64, u64), // the components' samples for each (largest h x v) pixels
}

impl Jpeg {
    /// JpegImageFile._open: Pillow's own marker walk up to the first SOS. None = the plugin refused the file.
    fn open(b: &[u8]) -> Option<Jpeg> {
        let mut j = Jpeg {
            w: 0,
            h: 0,
            layers: 0,
            exif: None,
            xmp: None,
            dpi: false,
            scan: false,
            progressive: false,
            multi_scan: false,
            samples: (0, 1),
        };
        let mut icc: Vec<&[u8]> = vec![];
        let mut p = 3;
        let byte = |p: &mut usize| -> Option<u8> {
            let c = b.get(*p).copied();
            *p += c.is_some() as usize;
            c
        };
        let mut cur = Some(0xFFu8);
        while let Some(c) = cur {
            if c != 0xFF {
                cur = byte(&mut p); // skip non-0xFF junk
                continue;
            }
            let Some(m) = byte(&mut p) else { break };
            match m {
                0xC0..=0xFE => {
                    if !matches!(m, 0xC8 | 0xD0..=0xD9 | 0xF0..=0xFD) {
                        let n = u16be(b.get(p..p + 2)?) as usize; // i16(fp.read(2)): struct.error
                        p += 2;
                        let s = if n > 2 { b.get(p..p + n - 2)? } else { &b[0..0] }; // _safe_read
                        p += s.len();
                        j.segment(m, s, &mut icc)?;
                    }
                    if m == 0xDA {
                        j.scan = true;
                        break;
                    }
                    cur = byte(&mut p);
                }
                0xFF => cur = Some(0xFF),
                0x00 => cur = byte(&mut p),
                _ => return None, // "no marker found"
            }
        }
        // ImageFile.__init__: a mode and a non-empty size (_read_dpi_from_exif never raises)
        (j.layers != 0 && j.w > 0 && j.h > 0).then_some(j)
    }

    /// The marker handlers (APP, SOF, DQT); None where they raise.
    fn segment<'a>(&mut self, m: u8, s: &'a [u8], icc: &mut Vec<&'a [u8]>) -> Option<()> {
        let xmp_ns = b"http://ns.adobe.com/xap/1.0/\0";
        match m {
            0xE0 if s.starts_with(b"JFIF") => {
                s.get(5..7)?;
                self.dpi |= s.len() >= 12 && matches!(s[7], 1 | 2);
            }
            0xE1 if s.starts_with(b"Exif\0\0") => match &mut self.exif {
                Some(e) => e.extend_from_slice(&s[6..]),
                None => self.exif = Some(s.to_vec()),
            },
            0xE1 if s.starts_with(xmp_ns) => self.xmp = Some(s[xmp_ns.len()..].to_vec()),
            0xE2 if s.starts_with(b"ICC_PROFILE\0") => icc.push(s),
            0xED if s.starts_with(b"Photoshop 3.0\0") => {
                let mut o = 14usize;
                while s.get(o..o + 4) == Some(&b"8BIM"[..]) {
                    let Some(c) = s.get(o + 4..o + 6) else { break }; // struct.error: caught
                    let code = u16be(c);
                    o += 6;
                    o += 1 + *s.get(o)? as usize; // IndexError: not caught
                    o += o & 1;
                    let Some(z) = s.get(o..o + 4) else { break };
                    let size = u32be(z) as usize;
                    o += 4;
                    if code == 0x03ED && s.len().min(o.saturating_add(size)).saturating_sub(o) < 14 {
                        break;
                    }
                    o = o.saturating_add(size);
                    o += o & 1;
                }
            }
            0xEE if s.starts_with(b"Adobe") => {
                s.get(5..7)?;
            }
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF | 0xDE => {
                let hdr = s.get(..5)?;
                self.h = u16be(&hdr[1..]) as u32;
                self.w = u16be(&hdr[3..]) as u32;
                if hdr[0] != 8 {
                    return None;
                }
                self.layers = *s.get(5)?;
                if !matches!(self.layers, 1 | 3 | 4) {
                    return None;
                }
                if !icc.is_empty() {
                    if icc.iter().min()?.len() < 14 {
                        return None;
                    }
                    icc.clear();
                }
                if (s.len() - 6) % 3 != 0 {
                    return None;
                }
                self.progressive = matches!(m, 0xC2 | 0xC6 | 0xCA | 0xCE);
                let hv: Vec<(u64, u64)> =
                    s[6..].chunks_exact(3).map(|c| ((c[1] >> 4) as u64, (c[1] & 15) as u64)).collect();
                let max = |f: fn(&(u64, u64)) -> u64| hv.iter().map(f).max().unwrap_or(1).max(1);
                self.samples = (hv.iter().map(|(h, v)| h * v).sum(), max(|c| c.0) * max(|c| c.1));
            }
            0xDA => self.multi_scan = self.progressive || s.first().is_some_and(|&n| n < self.layers),
            0xDB => {
                let mut q = s;
                while let Some(&v) = q.first() {
                    let l = 1 + if v >> 4 == 0 { 64 } else { 128 };
                    q = q.get(l..)?; // "bad quantization table marker"
                }
            }
            _ => {}
        }
        Some(())
    }

    /// What libjpeg holds beside the pixels while it decodes a picture in more than one scan: every coefficient, 2
    /// bytes a sample, until the last scan is in. Measured at 40 MP, progressive 4:4:4: 6 bytes a pixel.
    fn coefficient_bytes(&self, pixels: u64) -> u64 {
        if !self.multi_scan {
            return 0;
        }
        pixels.saturating_mul(2 * self.samples.0) / self.samples.1
    }

    fn load(self, b: &[u8]) -> Result<(Vec<u8>, Option<u8>), Error> {
        if !self.scan {
            return Err(BAD_IMAGE); // "cannot load this image"
        }
        let (w, h) = (self.w as usize, self.h as usize);
        // rawmode L -> JCS_GRAYSCALE; RGB -> RGBX (JCS_EXT_RGBX), whose first three bytes JCS_EXT_RGB writes with no
        // pad to drop; CMYK -> "CMYK;I" (inverted) over JCS_CMYK
        let (space, px) = match self.layers {
            1 => (1, 1),
            3 => (6, 3),
            _ => (4, 4),
        };
        let mut raw = Vec::with_capacity(w * h * px.max(3)); // grey widens to RGB in place
        raw.resize(w * h * px, 0);
        if unsafe {
            shim_jpeg_decode(b.as_ptr(), b.len(), space, w as c_int, h as c_int, px as c_int, raw.as_mut_ptr())
        } != 0
        {
            return Err(BAD_IMAGE);
        }
        let rgb = match self.layers {
            1 => widen(raw, 1, |p| [p[0]; 3]),
            3 => raw,
            _ => narrow4(raw, |p| cmyk2rgb([!p[0], !p[1], !p[2], !p[3]])),
        };
        // _open already read the EXIF for its DPI unless JFIF had one; a failure there is cached as "no EXIF"
        let pre_read = !self.dpi && self.exif.is_some();
        let o = match orientation(self.exif.as_deref(), self.xmp.as_deref()) {
            Ok(o) => o,
            Err(()) if pre_read => None,
            Err(()) => return Err(BAD_IMAGE),
        };
        Ok((rgb, o))
    }
}

/// Convert.c cmyk2rgb.
fn cmyk2rgb(p: [u8; 4]) -> [u8; 3] {
    let nk = 255 - p[3] as i32;
    let f = |c: u8| {
        let t = c as i32 * nk + 128;
        (nk - (((t >> 8) + t) >> 8)).clamp(0, 255) as u8
    };
    [f(p[0]), f(p[1]), f(p[2])]
}

// ------------------------------------------------------------------------------------------------ WebP

struct Webp {
    dec: *mut c_void,
    w: u32,
    h: u32,
    exif: Option<Vec<u8>>,
    xmp: Option<Vec<u8>>,
}

impl Drop for Webp {
    fn drop(&mut self) {
        unsafe { shim_webp_close(self.dec) }
    }
}

impl Webp {
    /// WebPImageFile._open: the header's size against the bomb limit, then WebPAnimDecoder (canvas = image size).
    fn open(b: &[u8], bomb: &dyn Fn(u64, u64) -> bool) -> Result<Webp, Error> {
        let s = &b[..b.len().min(30)];
        let size = match &s[12..16] {
            b"VP8 " if s.len() >= 30 && s[23..26] == [0x9d, 1, 0x2a] => Some((
                (u16::from_le_bytes([s[26], s[27]]) & 0x3fff) as u64,
                (u16::from_le_bytes([s[28], s[29]]) & 0x3fff) as u64,
            )),
            b"VP8X" if s.len() >= 30 => {
                Some((u32le(&[s[24], s[25], s[26], 0]) as u64 + 1, u32le(&[s[27], s[28], s[29], 0]) as u64 + 1))
            }
            b"VP8L" if s.len() >= 25 && s[20] == 0x2f => {
                let bits = u32le(&s[21..]);
                Some(((bits & 0x3fff) as u64 + 1, ((bits >> 14) & 0x3fff) as u64 + 1))
            }
            _ => None,
        };
        if size.is_some_and(|(w, h)| bomb(w, h)) {
            return Err(BAD_DIMENSIONS);
        }
        let (mut w, mut h) = (0, 0);
        let dec = unsafe { shim_webp_open(b.as_ptr(), b.len(), &mut w, &mut h) };
        if dec.is_null() {
            return Err(BAD_IMAGE); // "could not create decoder object"
        }
        let chunk = |c: &[u8; 5]| {
            let mut n = 0;
            let p = unsafe { shim_webp_chunk(dec, c.as_ptr() as *const c_char, &mut n) };
            (!p.is_null() && n > 0).then(|| unsafe { std::slice::from_raw_parts(p, n) }.to_vec())
        };
        Ok(Webp { dec, w, h, exif: chunk(b"EXIF\0"), xmp: chunk(b"XMP \0") })
    }

    fn load(self) -> Result<(Vec<u8>, Option<u8>), Error> {
        let o = orientation(self.exif.as_deref(), self.xmp.as_deref()).map_err(|_| BAD_IMAGE)?;
        // rawmode RGBX or RGBA; convert("RGB") drops the 4th byte either way, so a still image decodes to RGB
        let n = self.w as usize * self.h as usize;
        let mut rgb = vec![0u8; n * 3];
        match unsafe { shim_webp_still_rgb(self.dec, rgb.as_mut_ptr(), self.w as c_int, self.h as c_int) } {
            0 => return Ok((rgb, o)),
            1 => return Err(BAD_IMAGE),
            _ => drop(rgb),
        }
        let mut rgba = vec![0u8; n * 4];
        if unsafe { shim_webp_frame(self.dec, rgba.as_mut_ptr(), rgba.len()) } != 0 {
            return Err(BAD_IMAGE);
        }
        Ok((narrow4(rgba, |p| [p[0], p[1], p[2]]), o))
    }
}

// ------------------------------------------------------------------------------------------------ PNG

/// PngImagePlugin._MODES: what the "zip" decoder's unpacker leaves in Pillow's image, and bits per pixel.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    One,      // "1"
    L(u8),    // "L" from 2/4/8-bit grey
    I16,      // "I;16"
    Rgb(u8),  // "RGB" from 8/16-bit
    P(u8),    // "P" 1/2/4/8
    La,       // "LA"
    La16,     // "RGBA" from LA;16B
    Rgba(u8), // "RGBA" from 8/16-bit
}

fn png_kind(bd: u8, ct: u8) -> Option<(Kind, usize)> {
    Some(match (bd, ct) {
        (1, 0) => (Kind::One, 1),
        (2 | 4 | 8, 0) => (Kind::L(bd), bd as usize),
        (16, 0) => (Kind::I16, 16),
        (8 | 16, 2) => (Kind::Rgb(bd), 3 * bd as usize),
        (1 | 2 | 4 | 8, 3) => (Kind::P(bd), bd as usize),
        (8, 4) => (Kind::La, 16),
        (16, 4) => (Kind::La16, 32),
        (8 | 16, 6) => (Kind::Rgba(bd), 4 * bd as usize),
        _ => return None,
    })
}

#[derive(Default)]
struct PngInfo {
    exif: Option<Vec<u8>>,        // eXIf ("Exif\0\0" + data) or a tEXt "exif"
    raw_profile: Option<Vec<u8>>, // "Raw profile type exif" text
    xml: Option<Vec<u8>>,         // "XML:com.adobe.xmp" text value
    xmp: Option<Vec<u8>>,         // iTXt XML:com.adobe.xmp bytes
}

struct Png<'a> {
    b: &'a [u8],
    w: u32,
    h: u32,
    kind: Option<(Kind, usize)>,
    interlace: bool,
    palette: Option<&'a [u8]>,
    info: PngInfo,
    tile: Option<(usize, usize, [u32; 4])>, // first image data: position, length, extents
    n_frames: Option<u32>,
    seq: Option<u32>,
    bbox: Option<[u32; 4]>,
}

enum Flow {
    Data(usize),        // handled; data length (for the CRC)
    Idat(usize, usize), // IDAT / fdAT: image data position, length
    End,
}

const MAX_TEXT_CHUNK: usize = 1 << 20; // ImageFile.SAFEBLOCK

/// _safe_zlib_decompress: Ok(None) = zlib.error (the handler drops the value), Err = past MAX_TEXT_CHUNK.
fn text_inflate(d: &[u8]) -> Result<Option<Vec<u8>>, ()> {
    match miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(d, MAX_TEXT_CHUNK) {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.status == TINFLStatus::HasMoreOutput => Err(()),
        Err(e) if e.status == TINFLStatus::FailedCannotMakeProgress => Ok(Some(e.output)), // truncated: what came out
        Err(_) => Ok(None),
    }
}

/// ChunkStream.read(): a length and a \w{4} chunk id.
fn chunk_header(b: &[u8], p: usize) -> Option<(usize, [u8; 4])> {
    let s = b.get(p..p.checked_add(8)?)?;
    s[4..]
        .iter()
        .all(|c| c.is_ascii_alphanumeric() || *c == b'_')
        .then(|| (u32be(s) as usize, [s[4], s[5], s[6], s[7]]))
}

impl<'a> Png<'a> {
    /// PngImageFile._open: the chunks before the first IDAT, each CRC-checked.
    fn open(b: &'a [u8]) -> Option<Png<'a>> {
        let mut png = Png {
            b,
            w: 0,
            h: 0,
            kind: None,
            interlace: false,
            palette: None,
            info: PngInfo::default(),
            tile: None,
            n_frames: None,
            seq: None,
            bbox: None,
        };
        let mut p = 8;
        loop {
            let (n, cid) = chunk_header(b, p)?;
            let dp = p + 8;
            match png.chunk(&cid, dp, n).ok()? {
                Flow::Idat(ip, il) => {
                    png.tile = Some((ip, il, png.bbox.unwrap_or([0, 0, png.w, png.h])));
                    break;
                }
                Flow::End => break,
                Flow::Data(n) => {
                    let crc = b.get(dp + n..dp + n + 4)?;
                    if crc32(&[&cid, &b[dp..dp + n]]) != u32be(crc) {
                        return None;
                    }
                    p = dp + n + 4;
                }
            }
        }
        (png.kind.is_some() && png.w > 0 && png.h > 0).then_some(png)
    }

    /// PngStream.chunk_*: Err where the handler raises.
    fn chunk(&mut self, cid: &[u8; 4], p: usize, n: usize) -> Result<Flow, ()> {
        let b = self.b;
        match cid {
            b"IDAT" => return Ok(Flow::Idat(p, n)),
            b"IEND" => return Ok(Flow::End),
            b"fdAT" => {
                let s = if n < 4 { None } else { b.get(p..p + 4) }.ok_or(())?;
                let seq = u32be(s);
                if self.seq.map(|x| x as i64) != Some(seq as i64 - 1) {
                    return Err(());
                }
                self.seq = Some(seq);
                return Ok(Flow::Idat(p + 4, n - 4));
            }
            _ => {}
        }
        let s = b.get(p..p.checked_add(n).ok_or(())?).ok_or(())?; // _safe_read
        let mode = self.kind.map(|k| k.0);
        let short = |min: usize| if n < min { Err(()) } else { Ok(()) };
        match cid {
            b"IHDR" => {
                short(13)?;
                if self.w != 0 {
                    return Err(()); // a second header would resize the canvas under an fcTL box checked against the first
                }
                (self.w, self.h) = (u32be(s), u32be(&s[4..]));
                if let Some(k) = png_kind(s[8], s[9]) {
                    self.kind = Some(k);
                }
                self.interlace |= s[12] != 0;
                if s[11] != 0 {
                    return Err(()); // "unknown filter category"
                }
            }
            b"PLTE" if matches!(mode, Some(Kind::P(_))) => self.palette = Some(s),
            b"tRNS" => match mode {
                Some(Kind::Rgb(_)) => short(6)?,
                Some(Kind::One | Kind::L(_) | Kind::I16) => short(2)?,
                _ => {} // the transparency itself never changes convert("RGB")'s pixels
            },
            b"gAMA" => short(4)?,
            b"cHRM" => short(32)?,
            b"sRGB" => short(1)?,
            b"pHYs" => short(9)?,
            b"iCCP" => {
                let i = s.iter().position(|&c| c == 0).map_or(0, |i| i + 1); // s[s.find(b"\0") + 1]
                if *s.get(i).ok_or(())? != 0 {
                    return Err(());
                }
                text_inflate(&s[(i + 1).min(s.len())..])?;
            }
            b"tEXt" => {
                let (k, v) = split0(s);
                if k == b"exif" {
                    self.info.exif = Some(v.to_vec());
                } else {
                    self.text(k, v);
                }
            }
            b"zTXt" => {
                let (k, v) = split0(s);
                if v.first().is_some_and(|&c| c != 0) {
                    return Err(()); // unknown compression method
                }
                let v = text_inflate(v.get(1..).unwrap_or(&[]))?.unwrap_or_default();
                self.text(k, &v);
            }
            b"iTXt" => {
                let (k, r) = split0(s);
                let mut it = r.get(2..).unwrap_or(&[]).splitn(3, |&c| c == 0);
                if let (Some(&[cf, cm]), Some(lang), Some(tk), Some(v)) =
                    (r.get(..2).map(|x| [x[0], x[1]]).as_ref().map(|x| x.as_slice()), it.next(), it.next(), it.next())
                {
                    let v = match (cf, cm) {
                        (0, _) => Some(v.to_vec()),
                        (_, 0) => text_inflate(v)?,
                        _ => None,
                    };
                    if let (true, Some(v)) = (s.contains(&0), v) {
                        if k == b"XML:com.adobe.xmp" {
                            self.info.xmp = Some(v.clone());
                        }
                        if [lang, tk, &v].iter().all(|t| std::str::from_utf8(t).is_ok()) {
                            self.text(k, &v);
                        }
                    }
                }
            }
            b"eXIf" => self.info.exif = Some([&b"Exif\0\0"[..], s].concat()),
            b"acTL" => {
                short(8)?;
                if self.n_frames.is_some() {
                    self.n_frames = None;
                } else if !matches!(u32be(s), 0 | 0x8000_0001..) {
                    self.n_frames = Some(u32be(s));
                }
            }
            b"fcTL" => {
                short(26)?;
                let seq = u32be(s);
                if self.seq.map_or(seq != 0, |x| x as i64 != seq as i64 - 1) {
                    return Err(());
                }
                self.seq = Some(seq);
                let [w, h, x, y] = [4, 8, 12, 16].map(|o| u32be(&s[o..]) as u64);
                if x + w > self.w as u64 || y + h > self.h as u64 {
                    return Err(());
                }
                self.bbox = Some([x as u32, y as u32, (x + w) as u32, (y + h) as u32]);
            }
            _ => {}
        }
        Ok(Flow::Data(n))
    }

    fn text(&mut self, k: &[u8], v: &[u8]) {
        match k {
            b"Raw profile type exif" => self.info.raw_profile = Some(v.to_vec()),
            b"XML:com.adobe.xmp" => self.info.xml = Some(v.to_vec()),
            _ => {}
        }
    }

    /// ImageFile.load over the "zip" tile (ZipDecode.c), then load_end's walk over the chunks after the image data.
    fn load(mut self) -> Result<(Vec<u8>, Option<u8>), Error> {
        let (Some((kind, bits)), Some((ip, il, ext))) = (self.kind, self.tile) else {
            return Err(BAD_IMAGE);
        };
        let (w, h) = (self.w as usize, self.h as usize);
        let (xs, ys) = ((ext[2] - ext[0]) as usize, (ext[3] - ext[1]) as usize);
        let ppx = match kind {
            Kind::I16 => 2,
            Kind::Rgb(_) | Kind::La | Kind::La16 | Kind::Rgba(_) => 3,
            _ => 1,
        };
        let mut img = Vec::with_capacity(w * h * 3); // png_rgb widens 1 and 2 byte pixels in place
        img.resize(w * h * ppx, 0); // Pillow's new image memory is zeroed
                                    // the rows the decoder takes, in stream order: (length, pass, y)
        const OFFSET: [usize; 7] = [7, 3, 3, 1, 1, 0, 0];
        const COL0: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
        const ROW0: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
        const DCOL: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
        const DROW: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];
        let rows: Vec<(usize, usize, usize)> = if self.interlace {
            (0..7)
                .flat_map(|pass| {
                    let rl = ((xs + OFFSET[pass]) / DCOL[pass] * bits + 7) / 8;
                    (ROW0[pass]..if rl > 0 { ys } else { 0 }).step_by(DROW[pass]).map(move |y| (rl, pass, y))
                })
                .collect()
        } else {
            (0..ys).map(|y| ((xs * bits + 7) / 8, 0, y)).collect()
        };
        // The inflated stream, as Pillow's decoder sees it: `total` bytes from offset 0, of which `buf` holds
        // [base, base + pos). A non-wrapping buffer sized to the whole stream, slid down when full: deflate looks back
        // at most 32 KiB and a row is copied out once complete, so what stays is the last 32 KiB or the row in
        // progress, whichever starts earlier. Each call may write only up to `total`, as into the whole-stream buffer.
        const WINDOW: usize = 32768;
        let total: usize = rows.iter().map(|r| r.0 + 1).sum();
        let longest = rows.iter().map(|r| r.0 + 1).max().unwrap_or(0);
        let mut buf = vec![0u8; total.min(WINDOW + longest + (1 << 20))];
        let mut base = 0;
        let (mut z, mut pos, mut done, mut row_off) = (DecompressorOxide::new(), 0, 0, 0);
        let flags = zf::TINFL_FLAG_PARSE_ZLIB_HEADER
            | zf::TINFL_FLAG_COMPUTE_ADLER32
            | zf::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF
            | zf::TINFL_FLAG_HAS_MORE_INPUT;
        let b = self.b;
        // load_read: 64 KB reads that never cross a chunk; past each CRC the next chunk must be image data
        let (mut fp, mut left) = (ip, il);
        let mut prev_row = vec![];
        'feed: loop {
            while left == 0 {
                let (n, cid) = chunk_header(b, fp + 4).ok_or(BAD_IMAGE)?;
                fp += 12;
                match &cid {
                    b"IDAT" | b"DDAT" => left = n,
                    b"fdAT" => {
                        self.chunk(&cid, fp, n).map_err(|_| BAD_IMAGE)?;
                        (fp, left) = (fp + 4, n - 4);
                    }
                    _ => return Err(BAD_IMAGE), // the decoder still wants data: "image file is truncated"
                }
            }
            let take = left.min(65536);
            let mut s = &b[fp.min(b.len())..(fp + take).min(b.len())];
            (fp, left) = (fp + take, left - take);
            if s.is_empty() {
                return Err(BAD_IMAGE);
            }
            let feed_start = base + pos;
            loop {
                if pos == buf.len() && base + pos < total {
                    let keep = row_off.min(base + pos - WINDOW) - base;
                    buf.copy_within(keep..pos, 0);
                    (base, pos) = (base + keep, pos - keep);
                }
                let end = buf.len().min(total - base);
                let (st, nin, nout) = decompress(&mut z, s, &mut buf[..end], pos, flags);
                s = &s[nin..];
                pos += nout;
                if (st as i32) < 0 {
                    return Err(BAD_IMAGE);
                }
                // unfilter and unpack every complete row
                while done < rows.len() && row_off + rows[done].0 < base + pos {
                    let (rl, pass, y) = rows[done];
                    let at = row_off - base;
                    // unfiltered apart: buf is also the inflater's window
                    let mut cur = buf[at + 1..at + 1 + rl].to_vec();
                    let prev: &[u8] = if done > 0 && rows[done - 1].1 == pass { &prev_row } else { &[] };
                    unfilter(buf[at], &mut cur, prev, (bits + 7) / 8).map_err(|_| BAD_IMAGE)?;
                    if self.interlace {
                        for i in 0..(xs + OFFSET[pass]) / DCOL[pass] {
                            put(&mut img, (COL0[pass] + i * DCOL[pass] + y * w) * ppx, kind, &cur, i);
                        }
                    } else {
                        for x in 0..xs {
                            put(&mut img, (ext[0] as usize + x + (ext[1] as usize + y) * w) * ppx, kind, &cur, x);
                        }
                    }
                    row_off += rl + 1;
                    done += 1;
                    prev_row = cur;
                }
                if done == rows.len() {
                    break 'feed;
                }
                match st {
                    // Z_STREAM_END in the call that completed a row: Pillow stops there, the rows below stay zero
                    TINFLStatus::Done if base + pos == row_off && base + pos > feed_start => break 'feed,
                    TINFLStatus::Done => return Err(BAD_IMAGE),
                    _ if s.is_empty() || nin + nout == 0 => break,
                    _ => {}
                }
            }
        }
        // load_end: skip the rest of this chunk, then every chunk up to IEND (no CRC; handler errors still raise)
        let animated = self.n_frames.is_some_and(|n| n + self.bbox.is_none() as u32 > 1);
        fp += left;
        while let Some((n, cid)) = chunk_header(b, fp + 4) {
            fp += 12;
            if &cid == b"IEND" || (&cid == b"fcTL" && animated) {
                break;
            }
            match self.chunk(&cid, fp, n).map_err(|_| BAD_IMAGE)? {
                Flow::Idat(p, n) => fp = p + b.get(p..p + n).ok_or(BAD_IMAGE)?.len(),
                Flow::End => break,
                Flow::Data(n) => fp += n,
            }
        }
        let rgb = png_rgb(img, kind, self.palette)?;
        // PngImageFile.getexif: info["exif"], else the hex "Raw profile type exif"; XMP: the text key, else iTXt bytes
        let hex;
        let exif = match (&self.info.exif, &self.info.raw_profile) {
            (Some(e), _) => Some(e.as_slice()),
            (None, Some(r)) => {
                hex = from_hex(r).ok_or(BAD_IMAGE)?;
                Some(hex.as_slice())
            }
            _ => None,
        };
        let xmp = self.info.xml.as_deref().filter(|x| !x.is_empty()).or(self.info.xmp.as_deref());
        Ok((rgb, orientation(exif, xmp).map_err(|_| BAD_IMAGE)?))
    }
}

fn split0(s: &[u8]) -> (&[u8], &[u8]) {
    match s.iter().position(|&c| c == 0) {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => (s, &[]),
    }
}

/// bytes.fromhex("".join(value.split("\n")[3:])).
fn from_hex(v: &[u8]) -> Option<Vec<u8>> {
    let body: Vec<u8> = v.split(|&c| c == b'\n').skip(3).flatten().copied().collect();
    let mut it = body.into_iter().filter(|c| !c.is_ascii_whitespace());
    let mut out = vec![];
    while let Some(c) = it.next() {
        out.push(((c as char).to_digit(16)? * 16 + (it.next()? as char).to_digit(16)?) as u8);
    }
    Some(out)
}

/// ZipDecode.c's predictor; prev is empty on a pass's first row.
fn unfilter(f: u8, cur: &mut [u8], prev: &[u8], bpp: usize) -> Result<(), ()> {
    let up = |i: usize| prev.get(i).copied().unwrap_or(0) as i16;
    for i in 0..cur.len() {
        let a = if i >= bpp { cur[i - bpp] as i16 } else { 0 };
        let c = if i >= bpp { up(i - bpp) } else { 0 };
        let b = up(i);
        let pred = match f {
            0 => 0,
            1 => a,
            2 => b,
            3 => (a + b) / 2,
            4 => {
                let (pa, pb, pc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
                if pa <= pb && pa <= pc {
                    a
                } else if pb <= pc {
                    b
                } else {
                    c
                }
            }
            _ => return Err(()),
        };
        cur[i] = cur[i].wrapping_add(pred as u8);
    }
    Ok(())
}

/// The mode's unpacker for pixel i of a row, into Pillow's storage at img[o..].
fn put(img: &mut [u8], o: usize, kind: Kind, row: &[u8], i: usize) {
    let bitsv = |bd: usize| (row[i * bd / 8] >> (8 - bd - (i * bd) % 8)) & ((1u16 << bd) - 1) as u8;
    match kind {
        Kind::One => img[o] = if bitsv(1) != 0 { 255 } else { 0 },
        Kind::L(8) | Kind::P(8) => img[o] = row[i],
        Kind::L(bd) => img[o] = bitsv(bd as usize) * if bd == 2 { 0x55 } else { 0x11 },
        Kind::P(bd) => img[o] = bitsv(bd as usize),
        Kind::I16 => img[o..o + 2].copy_from_slice(&[row[2 * i + 1], row[2 * i]]),
        Kind::Rgb(8) => img[o..o + 3].copy_from_slice(&row[3 * i..3 * i + 3]),
        Kind::Rgb(_) => img[o..o + 3].copy_from_slice(&[row[6 * i], row[6 * i + 2], row[6 * i + 4]]),
        Kind::La => img[o..o + 3].fill(row[2 * i]),
        Kind::La16 => img[o..o + 3].fill(row[4 * i]),
        Kind::Rgba(8) => img[o..o + 3].copy_from_slice(&row[4 * i..4 * i + 3]),
        Kind::Rgba(_) => img[o..o + 3].copy_from_slice(&[row[8 * i], row[8 * i + 2], row[8 * i + 4]]),
    }
}

/// convert("RGB") from that storage (Convert.c bit2rgb, l2rgb, I16_RGB, p2rgb, la2rgb, rgba -> rgb).
fn png_rgb(img: Vec<u8>, kind: Kind, palette: Option<&[u8]>) -> Result<Vec<u8>, Error> {
    Ok(match kind {
        Kind::One | Kind::L(_) => widen(img, 1, |p| [p[0]; 3]),
        Kind::I16 => widen(img, 2, |p| [if p[1] == 0 { p[0] } else { 255 }; 3]),
        Kind::P(_) => {
            // putpalette: more than 256 entries is a ValueError at load; entries past the PLTE stay black
            let pal = palette.unwrap_or(&[]);
            if pal.len() / 3 > 256 {
                return Err(BAD_IMAGE);
            }
            let mut lut = [[0u8; 3]; 256];
            lut.iter_mut().zip(pal.chunks_exact(3)).for_each(|(e, c)| e.copy_from_slice(c));
            widen(img, 1, |p| lut[p[0] as usize])
        }
        _ => img,
    })
}

// ------------------------------------------------------------------------------------------------ encoders

/// cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92]) for a BGR img (c = 3). Empty if libjpeg refuses the
/// size (cv2 would answer ok=False).
pub fn encode_jpeg_q92(img: &Img) -> Vec<u8> {
    assert!(libs() && img.c == 3, "image libraries not loaded (OCRBLAZE_IMAGE_LIBS) or not BGR");
    let (mut p, mut n) = (std::ptr::null_mut(), 0 as c_ulong);
    let rc = unsafe { shim_jpeg_encode_bgr(img.d.as_ptr(), img.w as c_int, img.h as c_int, 92, &mut p, &mut n) };
    let out =
        if rc == 0 && !p.is_null() { unsafe { std::slice::from_raw_parts(p, n as usize) }.to_vec() } else { vec![] };
    unsafe { shim_free(p as *mut c_void) };
    out
}

/// An 8-bit RGB PNG of a BGR img (c = 3): the pixels cv2.imencode(".png", img) holds, not its bytes. Each row takes
/// the filter with the smallest sum of absolute differences (libpng's heuristic); deflate level 6.
pub fn encode_png(img: &Img) -> Vec<u8> {
    assert_eq!(img.c, 3);
    let stride = img.w * 3;
    let (mut raw, mut prev, mut cur) = (Vec::with_capacity((stride + 1) * img.h), vec![0u8; stride], vec![0u8; stride]);
    for row in img.d.chunks_exact(stride.max(1)).take(img.h) {
        cur.chunks_exact_mut(3).zip(row.chunks_exact(3)).for_each(|(o, p)| o.copy_from_slice(&[p[2], p[1], p[0]]));
        let filtered = |f: u8| -> Vec<u8> {
            let mut out = cur.clone();
            unfilter_inverse(f, &mut out, &cur, &prev);
            out
        };
        let (f, best) = (0..5u8)
            .map(|f| (f, filtered(f)))
            .min_by_key(|(_, v)| v.iter().map(|&x| (x as i8).unsigned_abs() as u64).sum::<u64>())
            .unwrap();
        raw.push(f);
        raw.extend_from_slice(&best);
        std::mem::swap(&mut prev, &mut cur);
    }
    let mut ihdr = [0u8; 13];
    ihdr[..4].copy_from_slice(&(img.w as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(img.h as u32).to_be_bytes());
    (ihdr[8], ihdr[9]) = (8, 2);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    for (t, d) in
        [(b"IHDR", &ihdr[..]), (b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6)[..]), (b"IEND", &[])]
    {
        out.extend_from_slice(&(d.len() as u32).to_be_bytes());
        out.extend_from_slice(t);
        out.extend_from_slice(d);
        out.extend_from_slice(&crc32(&[t, d]).to_be_bytes());
    }
    out
}

/// PNG filter f applied to row `cur` (RGB, 3 bytes per pixel) over `prev`, into out.
fn unfilter_inverse(f: u8, out: &mut [u8], cur: &[u8], prev: &[u8]) {
    for i in 0..cur.len() {
        let (a, b, c) =
            (if i >= 3 { cur[i - 3] as i16 } else { 0 }, prev[i] as i16, if i >= 3 { prev[i - 3] as i16 } else { 0 });
        let pred = match f {
            0 => 0,
            1 => a,
            2 => b,
            3 => (a + b) / 2,
            _ => {
                let (pa, pb, pc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
                if pa <= pb && pa <= pc {
                    a
                } else if pb <= pc {
                    b
                } else {
                    c
                }
            }
        };
        out[i] = cur[i].wrapping_sub(pred as u8);
    }
}

fn crc32(parts: &[&[u8]]) -> u32 {
    static T: OnceLock<[u32; 256]> = OnceLock::new();
    let t = T.get_or_init(|| {
        std::array::from_fn(|n| (0..8).fold(n as u32, |c, _| if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 }))
    });
    !parts.iter().flat_map(|p| p.iter()).fold(!0u32, |c, &b| t[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cvimg::{resize_area, resize_area_rows};

    fn noise(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    /// transpose_bgr as it was: a fresh buffer for every orientation.
    fn transpose_old(rgb: &[u8], w: usize, h: usize, o: Option<u8>) -> Img {
        let (ow, oh) = if matches!(o, Some(5..=8)) { (h, w) } else { (w, h) };
        let mut d = vec![0u8; ow * oh * 3];
        for y in 0..oh {
            for x in 0..ow {
                let (sx, sy) = match o {
                    Some(2) => (w - 1 - x, y),
                    Some(3) => (w - 1 - x, h - 1 - y),
                    Some(4) => (x, h - 1 - y),
                    Some(5) => (y, x),
                    Some(6) => (y, h - 1 - x),
                    Some(7) => (w - 1 - y, h - 1 - x),
                    Some(8) => (w - 1 - y, x),
                    _ => (x, y),
                };
                let (s, t) = ((sy * w + sx) * 3, (y * ow + x) * 3);
                d[t..t + 3].copy_from_slice(&[rgb[s + 2], rgb[s + 1], rgb[s]]);
            }
        }
        Img { w: ow, h: oh, c: 3, d }
    }

    /// A JPEG up to its first scan header: SOF `sof` with these sampling bytes, then a scan of `in_scan` components.
    fn jpeg_head(sof: u8, sampling: &[u8], in_scan: u8) -> Vec<u8> {
        let mut b = vec![0xFF, 0xD8, 0xFF, sof, 0, 8 + 3 * sampling.len() as u8, 8, 0, 64, 0, 64, sampling.len() as u8];
        sampling.iter().enumerate().for_each(|(i, &hv)| b.extend([i as u8 + 1, hv, 0]));
        b.extend([0xFF, 0xDA, 0, 6 + 2 * in_scan, in_scan]);
        (0..in_scan).for_each(|i| b.extend([i + 1, 0]));
        b.extend([0, 63, 0]);
        b
    }

    #[test]
    fn decode_budget_counts_what_a_multi_scan_jpeg_holds() {
        let bytes = |sof, sampling: &[u8], in_scan| {
            let j = Jpeg::open(&jpeg_head(sof, sampling, in_scan)).unwrap();
            decode_bytes(&Src::Jpeg(j), &[], 1000)
        };
        assert_eq!(bytes(0xC0, &[0x22, 0x11, 0x11], 3), 3000); // baseline, one scan: the pixels only
        assert_eq!(bytes(0xC2, &[0x11, 0x11, 0x11], 3), 9000); // progressive 4:4:4: 2 bytes a sample more
        assert_eq!(bytes(0xC2, &[0x22, 0x11, 0x11], 3), 6000); // progressive 4:2:0: half the samples
        assert_eq!(bytes(0xC2, &[0x11], 1), 5000); // progressive grey
        assert_eq!(bytes(0xC2, &[0x11, 0x11, 0x11, 0x11], 4), 12000); // progressive CMYK
        assert_eq!(bytes(0xC0, &[0x11, 0x11, 0x11], 1), 9000); // baseline, a scan for each colour
    }

    #[test]
    fn a_second_png_header_is_refused() {
        // A frame box checked against a 64x64 header, then a 16x16 header: the box used to index past the pixels.
        let chunk =
            |t: &[u8; 4], d: &[u8]| [&(d.len() as u32).to_be_bytes()[..], t, d, &crc32(&[t, d]).to_be_bytes()].concat();
        let ihdr = |s: u32| [&s.to_be_bytes()[..], &s.to_be_bytes(), &[8, 2, 0, 0, 0]].concat();
        let fctl = [&[0u8; 4][..], &64u32.to_be_bytes(), &64u32.to_be_bytes(), &[0; 14]].concat();
        let idat = miniz_oxide::deflate::compress_to_vec_zlib(&[0u8; 16 * 49], 6);
        let png = |second: bool| {
            let mut b = b"\x89PNG\r\n\x1a\n".to_vec();
            b.extend(chunk(b"IHDR", &ihdr(64)));
            b.extend(chunk(b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0]));
            b.extend(chunk(b"fcTL", &fctl));
            if second {
                b.extend(chunk(b"IHDR", &ihdr(16)));
            }
            b.extend(chunk(b"IDAT", &idat));
            b.extend(chunk(b"IEND", &[]));
            b
        };
        assert!(Png::open(&png(false)).is_some());
        assert!(Png::open(&png(true)).is_none());
    }

    const ORIENTATIONS: [Option<u8>; 10] =
        [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5), Some(6), Some(7), Some(8)];

    #[test]
    fn transpose_in_place_matches_the_copy() {
        for (i, &o) in ORIENTATIONS.iter().enumerate() {
            let (w, h) = (37, 23);
            let rgb = noise(w * h * 3, i as u64 + 7);
            assert_eq!(transpose_bgr(rgb.clone(), w, h, o), transpose_old(&rgb, w, h, o), "{o:?}");
        }
    }

    /// decode_fit's resize from turned rows against the old turn-then-resize, for every orientation, on both
    /// resize_area paths (integer scale: area_fast; any other: area_general) and the long side either way.
    #[test]
    fn fit_from_rows_matches_turn_then_resize() {
        let sizes = [(40, 20, 20), (60, 90, 30), (61, 37, 20), (37, 61, 20), (101, 99, 64), (33, 17, 16), (64, 16, 32)];
        for (n, &(w, h, max_side)) in sizes.iter().enumerate() {
            for (i, &o) in ORIENTATIONS.iter().enumerate() {
                let rgb = noise(w * h * 3, (n * 16 + i) as u64 + 1);
                let old = transpose_old(&rgb, w, h, o);
                let f = max_side as f64 / old.w.max(old.h) as f64;
                let (dw, dh) = ((old.w as f64 * f) as usize, (old.h as f64 * f) as usize);
                let want = resize_area(&old, dw, dh);
                let got = resize_area_rows(old.w, old.h, 3, dw, dh, |y, row| turned_row(&rgb, w, h, o, y, row));
                assert_eq!(got, want, "{w}x{h} -> {dw}x{dh}, {o:?}");
            }
        }
    }

    #[test]
    fn resize_area_rows_matches_resize_area() {
        for (n, &(w, h, cn, dw, dh)) in
            [(9, 7, 1, 3, 2), (100, 50, 3, 50, 25), (100, 50, 1, 25, 10), (99, 98, 3, 33, 49), (2000, 3, 3, 666, 1)]
                .iter()
                .enumerate()
        {
            let img = Img { w, h, c: cn, d: noise(w * h * cn, n as u64 + 99) };
            let got =
                resize_area_rows(w, h, cn, dw, dh, |y, row| row.copy_from_slice(&img.d[y * w * cn..(y + 1) * w * cn]));
            assert_eq!(got, resize_area(&img, dw, dh), "{w}x{h}x{cn} -> {dw}x{dh}");
        }
    }

    #[test]
    fn widen_and_narrow_match_the_copies() {
        let v = noise(3001 * 4, 5);
        assert_eq!(
            widen(v[..3001].to_vec(), 1, |p| [p[0]; 3]),
            v[..3001].iter().flat_map(|&x| [x, x, x]).collect::<Vec<_>>()
        );
        let i16 = |p: &[u8]| [if p[1] == 0 { p[0] } else { 255 }; 3];
        let mut two = v[..3000].to_vec();
        two.iter_mut().step_by(4).for_each(|b| *b = 0); // some high bytes zero
        assert_eq!(widen(two.clone(), 2, i16), two.chunks_exact(2).flat_map(i16).collect::<Vec<_>>());
        let cmyk = |p: [u8; 4]| cmyk2rgb([!p[0], !p[1], !p[2], !p[3]]);
        let want: Vec<u8> = v.chunks_exact(4).flat_map(|p| cmyk([p[0], p[1], p[2], p[3]])).collect();
        assert_eq!(narrow4(v.clone(), cmyk), want);
        let want: Vec<u8> = v.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
        assert_eq!(narrow4(v, |p| [p[0], p[1], p[2]]), want);
    }

    #[test]
    fn riff_chunks_steps_over_odd_sizes_and_stops_at_a_cut() {
        let mut b = b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0".to_vec();
        b.extend([0; 10]);
        b.extend(b"ALPH\x03\0\0\0abc\0"); // odd size: one pad byte
        b.extend(b"VP8 \x04\0\0\0abcd");
        b.extend(b"ANIM\xff\xff\0\0ab"); // cut short: named, then the walk ends
        let names: Vec<&[u8]> = riff_chunks(&b).collect();
        assert_eq!(names, [&b"VP8X"[..], b"ALPH", b"VP8 ", b"ANIM"]);
        assert_eq!(riff_chunks(&b[..19]).count(), 0);
    }
}
