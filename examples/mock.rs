//! A stand-in Backend for the contract checks (parity/server/contract.py), never an engine: image sizes from the real
//! PNG/JPEG/WebP headers, the specimen's lines (check/specimen_receipt.expected.json) for the specimen page,
//! real PNG crops, and fake JPEGs that remember their turn. Knobs: MOCK_READ_MS (engine delay, default 100); a
//! 16x16 page panics in read() (the internal_error path).
use ocrblaze::server::{env_int, Backend, Line, OcrError};
use std::{
    thread,
    time::{Duration, Instant},
};

const SPECIMEN: [&str; 25] = [
    "नमुना पेट्रोल पम्प",
    "Namuna Petrol Pump",
    "Okhaldhunga, Nepal Ph: 01-4301707",
    "PAN/VAT NO:",
    "648338014",
    "Abbreviated Tax Invoice",
    "Bill No: 6645",
    "Date: 2025-10-02",
    "Buyer:",
    "KRISHNA PRASAD LIMBU",
    "Particulars",
    "Qty",
    "Rate",
    "Amount",
    "Petrol (Ltr)",
    "5",
    "178.00",
    "890.00",
    "Sub Total",
    "890.00",
    "VAT 13%",
    "115.70",
    "Grand Total",
    "1,005.70",
    "धन्यवाद ! Thank you",
];
const BAD_IMAGE: OcrError = OcrError::new(400, "bad_image");

struct Mock {
    max_side: usize,
    max_pixels: u64,
    read_ms: u64,
}
struct Page {
    w: usize,
    h: usize,
    turns: i32, // numpy rot90 k since the specimen's upright
}

fn be16(b: &[u8], i: usize) -> Option<usize> {
    Some((*b.get(i)? as usize) << 8 | *b.get(i + 1)? as usize)
}
fn le(b: &[u8], i: usize, n: usize) -> Option<usize> {
    (0..n).rev().try_fold(0, |v, k| Some(v << 8 | *b.get(i + k)? as usize))
}

/// (format, width, height, turns recorded by rotated_jpeg)
fn probe(b: &[u8]) -> Option<(&'static str, usize, usize, i32)> {
    if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some(("image/png", be32(b, 16)?, be32(b, 20)?, 0));
    }
    if b.starts_with(b"RIFF") && b.get(8..12) == Some(b"WEBP") {
        let (w, h) = match b.get(12..16)? {
            b"VP8 " => (le(b, 26, 2)? & 0x3fff, le(b, 28, 2)? & 0x3fff),
            b"VP8L" => {
                let v = le(b, 21, 4)?;
                (1 + (v & 0x3fff), 1 + (v >> 14 & 0x3fff))
            }
            b"VP8X" => (1 + le(b, 24, 3)?, 1 + le(b, 27, 3)?),
            _ => return None,
        };
        return Some(("image/webp", w, h, 0));
    }
    if !b.starts_with(b"\xff\xd8\xff") {
        return None;
    }
    let (mut i, mut turns) = (2, 0);
    loop {
        let (marker, len) = (*b.get(i + 1)?, be16(b, i + 2)?);
        match marker {
            0xfe => {
                let note = std::str::from_utf8(b.get(i + 4..i + 2 + len)?).unwrap_or("");
                turns = note.strip_prefix("mock-turns=").and_then(|t| t.parse().ok()).unwrap_or(turns);
            }
            0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                return Some(("image/jpeg", be16(b, i + 7)?, be16(b, i + 5)?, turns))
            }
            0xda => return None,
            _ => {}
        }
        i += 2 + len;
    }
}
fn be32(b: &[u8], i: usize) -> Option<usize> {
    Some(be16(b, i)? << 16 | be16(b, i + 2)?)
}

impl Backend for Mock {
    type Page = Page;
    fn decode(&self, body: &[u8], ctype: &str, quarter: i32) -> Result<Page, OcrError> {
        let (fmt, w, h, turns) = probe(body).ok_or(BAD_IMAGE)?;
        if (w * h) as u64 > 2 * self.max_pixels {
            return Err(OcrError::new(400, "bad_dimensions")); // Pillow's DecompressionBombError, raised at open
        }
        if fmt != ctype {
            return Err(OcrError::new(415, "type_mismatch"));
        }
        if w < 16 || h < 16 || (w * h) as u64 > self.max_pixels {
            return Err(OcrError::new(400, "bad_dimensions"));
        }
        let (mut w, mut h) = (w, h);
        if w.max(h) > self.max_side {
            let f = self.max_side as f64 / w.max(h) as f64;
            (w, h) = ((w as f64 * f) as usize, (h as f64 * f) as usize);
        }
        if quarter % 2 != 0 {
            (w, h) = (h, w);
        }
        Ok(Page { w, h, turns: (turns + quarter).rem_euclid(4) })
    }
    fn dims(&self, p: &Page) -> (usize, usize) {
        (p.w, p.h)
    }
    fn read(&self, p: &Page, _red: bool, orient: bool, _until: Instant) -> Result<(Vec<Line>, Option<u16>), OcrError> {
        thread::sleep(Duration::from_millis(self.read_ms));
        assert!((p.w, p.h) != (16, 16), "mock engine bug");
        // orient: the recorded turns undone, as the engine finds them (k 1, turned anticlockwise, is put right by 90)
        let (turns, turn) = if orient { (0, Some([0, 90, 180, 270][p.turns as usize])) } else { (p.turns, None) };
        let (w, h) = if turns != p.turns && p.turns % 2 == 1 { (p.h, p.w) } else { (p.w, p.h) };
        if (w, h, turns) != (900, 1300, 0) {
            return Ok((vec![line(0, "mock")], turn));
        }
        Ok((SPECIMEN.iter().enumerate().map(|(i, t)| line(i, t)).collect(), turn))
    }
    fn line(&self, p: &Page, r: [u32; 4]) -> Result<(String, f64), OcrError> {
        thread::sleep(Duration::from_millis(self.read_ms / 4));
        let inside = |l: &Line| {
            let (cx, cy) = ((l.bx[0][0] + l.bx[2][0]) / 2.0, (l.bx[0][1] + l.bx[2][1]) / 2.0);
            (r[0] as f64..r[2] as f64).contains(&cx) && (r[1] as f64..r[3] as f64).contains(&cy)
        };
        let found = self.read(p, false, false, Instant::now() + Duration::from_secs(60))?.0.into_iter().find(inside);
        Ok(found.map_or((String::new(), 0.0), |l| (l.text, l.score)))
    }
    fn rotated_jpeg(&self, p: &Page) -> Result<Vec<u8>, OcrError> {
        let note = format!("mock-turns={}", p.turns);
        let mut j = vec![0xff, 0xd8, 0xff, 0xfe];
        j.extend((note.len() as u16 + 2).to_be_bytes());
        j.extend(note.bytes());
        j.extend([0xff, 0xc0, 0, 17, 8]);
        j.extend((p.h as u16).to_be_bytes());
        j.extend((p.w as u16).to_be_bytes());
        j.extend([3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1, 0xff, 0xd9]);
        Ok(j)
    }
    fn crop_png(&self, _: &Page, r: [u32; 4], redact: &[[u32; 4]]) -> Result<Vec<u8>, OcrError> {
        let (w, h) = ((r[2] - r[0]) as usize, (r[3] - r[1]) as usize);
        if w > 640 {
            return Ok(png(640, 1.max((h as f64 * (640.0 / w as f64)) as usize), |_, _| false));
        }
        Ok(png(w, h, |x, y| {
            redact
                .iter()
                .any(|d| (d[0] as usize..d[2] as usize).contains(&x) && (d[1] as usize..d[3] as usize).contains(&y))
        }))
    }
}

/// The i-th specimen line, 50 px apart, boxes and score already Python-rounded.
fn line(i: usize, text: &str) -> Line {
    let (x0, y0) = (60.5, 40.0 + 50.0 * i as f64);
    let (x1, y1) = (x0 + 14.0 * text.chars().count() as f64, y0 + 30.2);
    Line { text: text.into(), bx: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], score: (9000 + 37 * i) as f64 / 10000.0 }
}

/// An RGB PNG, white with black where `black`; zlib stored blocks.
fn png(w: usize, h: usize, black: impl Fn(usize, usize) -> bool) -> Vec<u8> {
    let mut raw = Vec::with_capacity((3 * w + 1) * h);
    for y in 0..h {
        raw.push(0);
        for x in 0..w {
            raw.extend([if black(x, y) { 0 } else { 255 }; 3]);
        }
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, c) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        z.extend((c.len() as u16).to_le_bytes());
        z.extend((!(c.len() as u16)).to_le_bytes());
        z.extend(*c);
    }
    let (a, b) =
        raw.iter().fold((1u32, 0u32), |(a, b), &v| ((a + v as u32) % 65521, (b + (a + v as u32) % 65521) % 65521));
    z.extend((b << 16 | a).to_be_bytes());
    let mut ihdr = Vec::new();
    ihdr.extend((w as u32).to_be_bytes());
    ihdr.extend((h as u32).to_be_bytes());
    ihdr.extend([8, 2, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    for (t, d) in [(b"IHDR", ihdr), (b"IDAT", z), (b"IEND", vec![])] {
        out.extend((d.len() as u32).to_be_bytes());
        let body = [&t[..], &d].concat();
        let crc = !body.iter().fold(!0u32, |c, &v| {
            (0..8).fold(c ^ v as u32, |c, _| if c & 1 != 0 { 0xedb88320 ^ c >> 1 } else { c >> 1 })
        });
        out.extend(body);
        out.extend(crc.to_be_bytes());
    }
    out
}

fn main() {
    let mock = || Mock {
        max_side: env_int("OCRBLAZE_MAX_SIDE", 2000) as usize,
        max_pixels: env_int("OCRBLAZE_MAX_PIXELS", 4_500_000) as u64,
        read_ms: env_int("MOCK_READ_MS", 100) as u64,
    };
    if let Err(e) = ocrblaze::server::serve(mock) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
