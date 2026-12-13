//! The HTTP server: std only, one thread per connection, one page in the engine at a time. Its answers are written
//! the way Python's `json.dumps` and `http.server` write them (it was first a port of a Python service built on
//! RapidOCR), so a client of that service sees the same bytes: routes, status lines, headers, JSON, auth, limits,
//! timeouts and the one log line per request. The engine and all pixel work plug in behind `Backend`.
//! Unix only (poll/signal through libc, which std already links).
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::os::fd::AsRawFd;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::{cell::Cell, collections::HashMap, thread};

/// The `model` field of every answer: OCRBLAZE_MODEL_ID, default "pp-ocrv5-mobile-devanagari". Clients can pin it.
pub fn model_id() -> &'static str {
    static ID: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ID.get_or_init(|| env_raw("OCRBLAZE_MODEL_ID").unwrap_or_else(|| "pp-ocrv5-mobile-devanagari".into()))
}
const MAX_LINE: usize = 8192;
const MAX_HEADERS: usize = 32;
const TOKEN_MIN: usize = 32;
const DRAIN_S: f64 = 2.0;
const CROP_MAX_REDACT: usize = 32;
const CROP_MAX_BOXES: usize = 16;
const CROP_PAD_MIN: i64 = 4;
const TYPES: [&str; 3] = ["image/jpeg", "image/png", "image/webp"];
const PDF: &str = "application/pdf";
const MAX_PAGE_DIGITS: usize = 5;
const ROUTES: [&str; 5] = ["/health", "/ocr", "/rotate", "/crop", "/line"];
const BUSY: &[u8] = b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json; charset=utf-8\r\n\
Content-Length: 17\r\nConnection: close\r\n\r\n{\"error\": \"busy\"}";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OcrError {
    pub status: u16,
    pub code: &'static str,
}
impl OcrError {
    pub const fn new(status: u16, code: &'static str) -> Self {
        Self { status, code }
    }
}
const E_BUSY: OcrError = OcrError::new(503, "busy");
const E_GEOMETRY: OcrError = OcrError::new(400, "bad_geometry");

/// One recognised line. `bx` and `score` must already be Python-rounded (`round(x, 1)`, `round(s, 4)`): the
/// server only formats them, as `json.dumps` would.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub text: String,
    pub bx: [[f64; 2]; 4],
    pub score: f64,
}

/// The image side. Every rectangle the server hands over is already validated, padded and clipped to the page.
pub trait Backend: Send + Sync + 'static {
    type Page: Send;
    /// the Python reference decode(): declared type vs real format (415 type_mismatch), pixel count from the header
    /// (400 bad_dimensions), decode (400 bad_image), EXIF transpose, cap the long side to OCRBLAZE_MAX_SIDE, then
    /// numpy.rot90(k = `quarter`: 0, -1, 2, 1). `ctype` is one of image/jpeg|png|webp. Runs under the decoding lock.
    fn decode(&self, body: &[u8], ctype: &str, quarter: i32) -> Result<Self::Page, OcrError>;
    /// (width, height) of the decoded, capped, turned page.
    fn dims(&self, page: &Self::Page) -> (usize, usize);
    /// The engine on the whole page. The server holds the engine lock: one read/line call at a time.
    /// `red` (`/ocr?channel=red`): the text finder sees the page's red channel alone; lines are read from the page.
    /// Past `until` (OCRBLAZE_PAGE_TIMEOUT_S after the read starts) the page is given up: 400 page_too_slow.
    /// `orient` (`/ocr?orient=auto`): the page is put upright first. The second half of the answer is Some(the
    /// clockwise turn, 0/90/180/270, that made it upright), with the lines read from the upright page; None when it
    /// could not be told (or `orient` is off) and the page was read as it is.
    fn read(
        &self,
        page: &Self::Page,
        red: bool,
        orient: bool,
        until: Instant,
    ) -> Result<(Vec<Line>, Option<u16>), OcrError>;
    /// The recogniser alone on `rect` (x0, y0, x1, y1): line_crop's rectangle, already padded and clipped by the
    /// server. ("", 0.0) when nothing is read; the score already rounded to 4 digits. Under the engine lock.
    fn line(&self, page: &Self::Page, rect: [u32; 4]) -> Result<(String, f64), OcrError>;
    /// cv2.imencode(".jpg", page, quality 92): pixels only, no metadata; failure is 400 bad_image.
    fn rotated_jpeg(&self, page: &Self::Page) -> Result<Vec<u8>, OcrError>;
    /// render_crop's pixel half: cut `rect` (padded and clipped by the server), fill every `redact` rectangle
    /// (relative to `rect`, clipped, non-empty) with black, then if wider than 640 px resize with INTER_AREA to
    /// (640, max(1, int(h * (640 / w)))), and encode PNG (failure is 500 internal). Under the decoding lock.
    fn crop_png(&self, page: &Self::Page, rect: [u32; 4], redact: &[[u32; 4]]) -> Result<Vec<u8>, OcrError>;
    /// Page `page` (from 1) of a PDF, as decode() gives a picture (capped, then turned), and the document's page
    /// count. Only /ocr takes PDFs, and only with OCRBLAZE_PDF_MAX_BYTES set. Under the rendering lock, without the
    /// engine: the child may take OCRBLAZE_PDF_TIMEOUT_S.
    fn decode_pdf(&self, _body: &[u8], _page: usize, _quarter: i32) -> Result<(Self::Page, usize), OcrError> {
        Err(OcrError::new(415, "unsupported_type"))
    }
    /// Whether `/ocr?layout=1` can be answered (OCRBLAZE_LAYOUT_DIR is set); else it is 503 not_configured.
    #[cfg(feature = "layout")]
    fn layout(&self) -> bool {
        false
    }
    /// read(), then the page's blocks and tables (`/ocr?layout=1`). Under the engine lock, within `until` too.
    #[cfg(feature = "layout")]
    fn read_layout(
        &self,
        _page: &Self::Page,
        _red: bool,
        _until: Instant,
    ) -> Result<(Vec<Line>, crate::layout::Layout), OcrError> {
        Err(OcrError::new(503, "not_configured"))
    }
}

// ---------------------------------------------------------------- settings (env, parsed like Python int()/float())

fn env_raw(name: &str) -> Option<String> {
    std::env::var_os(name).map(|v| v.into_string().unwrap_or_else(|_| die(name, "not UTF-8")))
}

fn die(name: &str, why: &str) -> ! {
    eprintln!("invalid {name}: {why}");
    std::process::exit(1)
}

/// Python's int(): surrounding whitespace, a sign, Unicode decimal digits, single underscores between digits.
pub fn env_int(name: &str, default: i64) -> i64 {
    let Some(raw) = env_raw(name) else {
        return default;
    };
    let s = py_strip(&raw);
    let (neg, digits) = match s.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let mut v: i64 = 0;
    let mut prev_digit = false;
    for (i, c) in digits.chars().enumerate() {
        if c == '_' && prev_digit && i + 1 < digits.chars().count() {
            prev_digit = false;
            continue;
        }
        let Some(d) = decimal_value(c) else { die(name, "not an integer") };
        v = v.checked_mul(10).and_then(|v| v.checked_add(d as i64)).unwrap_or_else(|| die(name, "too large"));
        prev_digit = true;
    }
    if !prev_digit {
        die(name, "not an integer")
    }
    if neg {
        -v
    } else {
        v
    }
}

fn env_float(name: &str, default: f64) -> f64 {
    let Some(raw) = env_raw(name) else {
        return default;
    };
    let s = py_strip(&raw);
    let b = s.as_bytes();
    let underscores_ok = b.iter().enumerate().all(|(i, &c)| {
        c != b'_' || (i > 0 && i + 1 < b.len() && b[i - 1].is_ascii_digit() && b[i + 1].is_ascii_digit())
    });
    match s.replace('_', "").parse::<f64>() {
        Ok(v) if underscores_ok => v,
        _ => die(name, "not a number"),
    }
}

struct Settings {
    host: String,
    port: i64,
    threads: i64,
    max_side: i64,
    det_max_side: i64,
    max_bytes: i64,
    pdf_max_bytes: i64,
    max_pixels: i64,
    header_s: f64,
    body_s: f64,
    io_s: f64,
    queue_s: f64,
    page_s: f64,
    max_pending: usize,
    crop_max_pending: usize,
    max_connections: usize,
    token: Option<Vec<u8>>,
}

impl Settings {
    fn from_env() -> Self {
        let count = |name, default| {
            usize::try_from(env_int(name, default))
                .unwrap_or_else(|_| die(name, "semaphore initial value must be >= 0"))
        };
        // The shared token, or None: blank or short counts as not configured (fail closed).
        let token = env_raw("OCRBLAZE_SERVICE_TOKEN").unwrap_or_default();
        let token = py_strip(&token);
        Settings {
            host: env_raw("OCRBLAZE_HOST").unwrap_or_else(|| "127.0.0.1".into()),
            port: env_int("OCRBLAZE_PORT", 8868),
            threads: env_int("OCRBLAZE_THREADS", 2),
            max_side: env_int("OCRBLAZE_MAX_SIDE", 2000),
            det_max_side: env_int("OCRBLAZE_DET_MAX_SIDE", 0),
            max_bytes: env_int("OCRBLAZE_MAX_BYTES", 4 * 1024 * 1024),
            pdf_max_bytes: env_int("OCRBLAZE_PDF_MAX_BYTES", 0), // 0: PDFs refused (415)
            max_pixels: env_int("OCRBLAZE_MAX_PIXELS", 4_500_000),
            header_s: env_float("OCRBLAZE_HEADER_TIMEOUT_S", 5.0),
            body_s: env_float("OCRBLAZE_BODY_TIMEOUT_S", 5.0),
            io_s: env_float("OCRBLAZE_IO_TIMEOUT_S", 10.0),
            queue_s: env_float("OCRBLAZE_QUEUE_WAIT_S", 15.0),
            // below the queue wait: a page that waits behind one given up is still read
            page_s: env_float("OCRBLAZE_PAGE_TIMEOUT_S", 12.0),
            max_pending: count("OCRBLAZE_MAX_PENDING", 4),
            crop_max_pending: count("OCRBLAZE_CROP_MAX_PENDING", 4),
            max_connections: count("OCRBLAZE_MAX_CONNECTIONS", 16),
            token: (token.chars().count() >= TOKEN_MIN).then(|| token.as_bytes().to_vec()),
        }
    }
}

// ---------------------------------------------------------------- time, semaphores, watchdog

fn secs(s: f64) -> Duration {
    Duration::try_from_secs_f64(s.max(0.0)).unwrap_or(Duration::from_secs(1 << 32))
}
fn after(s: f64) -> Instant {
    let now = Instant::now();
    now.checked_add(secs(s)).unwrap_or(now + Duration::from_secs(1 << 32))
}
fn left(until: Instant) -> Option<Duration> {
    until.checked_duration_since(Instant::now()).filter(|d| !d.is_zero())
}
fn ms(since: Instant) -> u64 {
    (since.elapsed().as_secs_f64() * 1000.0).round_ties_even() as u64 // Python round(): half to even
}
fn set_timeout(s: &TcpStream, d: Duration) {
    let d = Some(d.max(Duration::from_micros(1)));
    let _ = s.set_read_timeout(d);
    let _ = s.set_write_timeout(d);
}

/// threading.BoundedSemaphore / Lock with acquire(timeout): `until` None is a non-blocking try.
struct Sem(Mutex<usize>, Condvar);
struct Permit(Arc<Sem>);
impl Drop for Permit {
    fn drop(&mut self) {
        *self.0 .0.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.0 .1.notify_one();
    }
}
fn sem(n: usize) -> Arc<Sem> {
    Arc::new(Sem(Mutex::new(n), Condvar::new()))
}
fn acquire(s: &Arc<Sem>, until: Option<Instant>) -> Option<Permit> {
    let mut n = s.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if *n > 0 {
            *n -= 1;
            return Some(Permit(s.clone()));
        }
        let wait = left(until?)?;
        n = s.1.wait_timeout(n, wait).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Closes connections whose request line and headers did not arrive in time. One thread for all of them: a socket
/// timeout bounds each read, not the total, and a client can send one byte just under it, forever.
#[derive(Default)]
struct Watchdog(Mutex<HashMap<u64, (Instant, TcpStream)>>);
impl Watchdog {
    fn arm(&self, id: u64, s: &TcpStream, seconds: f64) {
        if let Ok(s) = s.try_clone() {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).insert(id, (after(seconds), s));
        }
    }
    fn disarm(&self, id: u64) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }
    fn run(&self) {
        loop {
            thread::sleep(Duration::from_millis(250));
            let now = Instant::now();
            let late: Vec<TcpStream> = {
                let mut m = self.0.lock().unwrap_or_else(|e| e.into_inner());
                let ids: Vec<u64> = m.iter().filter(|(_, (d, _))| *d <= now).map(|(id, _)| *id).collect();
                ids.iter().filter_map(|id| m.remove(id)).map(|(_, s)| s).collect()
            };
            for s in late {
                let _ = s.shutdown(Shutdown::Both); // the handler's pending read returns; its thread ends
            }
        }
    }
}

// ---------------------------------------------------------------- Python formatting: json.dumps, repr, dates

/// json.dumps of a str: ensure_ascii=False in answers (Devanagari stays raw UTF-8), True in log lines.
pub fn js(s: &str, ascii: bool) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            '\x08' => o.push_str("\\b"),
            '\x0c' => o.push_str("\\f"),
            c if c < ' ' || (ascii && c > '~') => {
                let mut units = [0u16; 2];
                for u in c.encode_utf16(&mut units) {
                    o.push_str(&format!("\\u{u:04x}"));
                }
            }
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// float.__repr__ as json.dumps writes it: shortest round-trip digits, exponent when decpt <= -4 or > 16.
fn pyf(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let e = format!("{:e}", x.abs()); // shortest round-trip, d.ddde[-]x
    let (m, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let digits: String = m.chars().filter(char::is_ascii_digit).collect();
    let decpt = exp + 1;
    let n = digits.len() as i32;
    let s = if decpt <= -4 || decpt > 16 {
        let frac = if n > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        format!("{}{frac}e{}{:02}", &digits[..1], if exp < 0 { '-' } else { '+' }, exp.abs())
    } else if decpt <= 0 {
        format!("0.{}{digits}", "0".repeat(-decpt as usize))
    } else if decpt >= n {
        format!("{digits}{}.0", "0".repeat((decpt - n) as usize))
    } else {
        format!("{}.{}", &digits[..decpt as usize], &digits[decpt as usize..])
    };
    if x < 0.0 {
        format!("-{s}")
    } else {
        s
    }
}

/// repr() of a str whose chars are all latin-1 (the request line is decoded iso-8859-1).
fn py_repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::from(q);
    for c in s.chars() {
        match c {
            c if c == q || c == '\\' => {
                o.push('\\');
                o.push(c)
            }
            '\t' => o.push_str("\\t"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            c if c < ' ' || ('\x7f'..='\u{a0}').contains(&c) || c == '\u{ad}' => {
                o.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => o.push(c),
        }
    }
    o.push(q);
    o
}

/// email.utils.formatdate(usegmt=True), as http.server's Date header.
fn http_date() -> String {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let (days, rem) = (t.div_euclid(86400), t.rem_euclid(86400));
    let (z, wd) = (days + 719468, ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"][days.rem_euclid(7) as usize]);
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][m as usize - 1];
    format!("{wd}, {d:02} {mon} {y:04} {:02}:{:02}:{:02} GMT", rem / 3600, rem / 60 % 60, rem % 60)
}

fn b64(data: &[u8]) -> String {
    const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            o.push(if i <= c.len() { A[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    o
}

/// uuid.uuid4().hex[:16]: 16 lowercase hex digits, the 13th is the version nibble 4.
fn new_rid() -> String {
    let mut h = RandomState::new().build_hasher();
    h.write_u128(SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
    let mut s = format!("{:016x}", h.finish());
    s.replace_range(12..13, "4");
    s
}

fn log(line: String) {
    let mut e = io::stderr().lock();
    let _ = e.write_all(format!("{line}\n").as_bytes());
    let _ = e.flush();
}

// ---------------------------------------------------------------- Python str semantics on latin-1 text

fn latin1(b: &[u8]) -> String {
    b.iter().map(|&c| c as char).collect()
}
fn py_space(c: char) -> bool {
    matches!(c, '\t'..='\r' | '\x1c'..='\x1f' | ' ') || c.is_whitespace()
}
fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}
fn py_lower(s: &str) -> String {
    s.to_lowercase()
}

/// The zero of every Unicode decimal-digit run (str.isdecimal, Python 3.12 / Unicode 15.0): int() takes them.
const ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66, 0xde6, 0xe50, 0xed0,
    0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90, 0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620,
    0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10, 0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0,
    0x112f0, 0x11450, 0x114d0, 0x11650, 0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50,
    0x16a60, 0x16ac0, 0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950,
    0x1fbf0,
];
/// str.isdigit but not isdecimal (superscripts, circled digits...): they pass isdigit() and then int() raises
/// ValueError, which the Python reference answers 500 internal.
const DIGIT_ONLY: [(u32, u32); 20] = [
    (0xb2, 0xb3),
    (0xb9, 0xb9),
    (0x1369, 0x1371),
    (0x19da, 0x19da),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2460, 0x2468),
    (0x2474, 0x247c),
    (0x2488, 0x2490),
    (0x24ea, 0x24ea),
    (0x24f5, 0x24fd),
    (0x24ff, 0x24ff),
    (0x2776, 0x277e),
    (0x2780, 0x2788),
    (0x278a, 0x2792),
    (0x10a40, 0x10a43),
    (0x10e60, 0x10e68),
    (0x11052, 0x1105a),
    (0x1f100, 0x1f10a),
];
fn decimal_value(c: char) -> Option<u32> {
    let c = c as u32;
    let i = ZEROS.partition_point(|&z| z <= c).checked_sub(1)?;
    (c - ZEROS[i] < 10).then(|| c - ZEROS[i])
}
fn py_isdigit(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| decimal_value(c).is_some() || DIGIT_ONLY.iter().any(|&(a, b)| (a..=b).contains(&(c as u32))))
}
/// int() of an isdigit() string: None where Python raises ValueError (a non-decimal digit, or past the 4300-digit
/// limit). Values past u64 saturate; they are only compared.
fn py_int_digits(s: &str) -> Option<u64> {
    if s.chars().count() > 4300 {
        return None;
    }
    s.chars().try_fold(0u64, |v, c| Some(v.saturating_mul(10).saturating_add(decimal_value(c)? as u64)))
}

// ---------------------------------------------------------------- query geometry (urllib.parse semantics)

/// urllib.parse.unquote_plus(errors="replace"): %XX in each ASCII run, decoded as UTF-8; other chars kept.
fn unquote_plus(s: &str) -> String {
    let s = s.replace('+', " ");
    if !s.contains('%') {
        return s;
    }
    let hex = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
    let mut out = String::new();
    let mut run: Vec<u8> = Vec::new();
    let flush = |run: &mut Vec<u8>, out: &mut String| {
        let mut bytes = Vec::with_capacity(run.len());
        let mut i = 0;
        while i < run.len() {
            match (run[i], run.get(i + 1).and_then(|&b| hex(b)), run.get(i + 2).and_then(|&b| hex(b))) {
                (b'%', Some(h), Some(l)) => {
                    bytes.push(h << 4 | l);
                    i += 3
                }
                (b, ..) => {
                    bytes.push(b);
                    i += 1
                }
            }
        }
        out.push_str(&String::from_utf8_lossy(&bytes));
        run.clear();
    };
    for c in s.chars() {
        if c.is_ascii() {
            run.push(c as u8);
        } else {
            flush(&mut run, &mut out);
            out.push(c);
        }
    }
    flush(&mut run, &mut out);
    out
}

/// parse_qs(qs, keep_blank_values=True, strict_parsing=True, max_num_fields=max), keys in first-seen order.
fn parse_qs(qs: &str, max: usize) -> Option<Vec<(String, Vec<String>)>> {
    let mut q: Vec<(String, Vec<String>)> = Vec::new();
    if qs.is_empty() {
        return Some(q);
    }
    if 1 + qs.matches('&').count() > max {
        return None;
    }
    for field in qs.split('&') {
        let (name, value) = field.split_once('=')?;
        let (name, value) = (unquote_plus(name), unquote_plus(value));
        match q.iter_mut().find(|(k, _)| *k == name) {
            Some((_, vs)) => vs.push(value),
            None => q.push((name, vec![value])),
        }
    }
    Some(q)
}

enum Fail {
    Ocr(OcrError),
    Gone,                   // the client went away or stalled: 499, nothing to answer
    Internal(&'static str), // what the Python reference's `except Exception` logs as the exception's class name
}
impl From<OcrError> for Fail {
    fn from(e: OcrError) -> Self {
        Fail::Ocr(e)
    }
}

/// x0,y0,x1,y1 as non-negative integers with x0 < x1 and y0 < y1, or 400 bad_geometry.
fn parse_box(text: &str) -> Result<[i64; 4], Fail> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.len() != 4 || !parts.iter().all(|p| py_isdigit(p) && p.chars().count() <= 6) {
        return Err(E_GEOMETRY.into());
    }
    let mut v = [0i64; 4];
    for (slot, p) in v.iter_mut().zip(&parts) {
        *slot = py_int_digits(p).ok_or(Fail::Internal("ValueError"))? as i64;
    }
    if v[2] <= v[0] || v[3] <= v[1] {
        return Err(E_GEOMETRY.into());
    }
    Ok(v)
}

/// The crop boxes and the boxes to black out, from the query string (never logged).
type Boxes = Vec<[i64; 4]>;
fn crop_geometry(query: &str) -> Result<(Boxes, Boxes), Fail> {
    let q = parse_qs(query, CROP_MAX_BOXES + 2).ok_or(E_GEOMETRY)?;
    let get = |k: &str| q.iter().find(|(n, _)| n == k).map(|(_, v)| v);
    let boxes = get("box").map(Vec::as_slice).unwrap_or(&[]);
    if !(1..=CROP_MAX_BOXES).contains(&boxes.len())
        || get("redact").is_some_and(|r| r.len() != 1)
        || q.iter().any(|(n, _)| n != "box" && n != "redact")
    {
        return Err(E_GEOMETRY.into());
    }
    let redact = get("redact").map_or("", |r| r[0].as_str());
    let redact = redact.split(';').filter(|b| !b.is_empty()).map(parse_box).collect::<Result<Vec<_>, _>>()?;
    if redact.len() > CROP_MAX_REDACT {
        return Err(E_GEOMETRY.into());
    }
    Ok((boxes.iter().map(|b| parse_box(b)).collect::<Result<_, _>>()?, redact))
}

/// The one box /line reads, from the query string (never logged).
fn line_geometry(query: &str) -> Result<[i64; 4], Fail> {
    match parse_qs(query, 2).as_deref() {
        Some([(name, boxes)]) if name == "box" && boxes.len() == 1 => parse_box(&boxes[0]),
        _ => Err(E_GEOMETRY.into()),
    }
}

/// `b` grown by `pad` on every side and clipped to the page, or 400 bad_geometry when that leaves nothing.
fn clip(b: [i64; 4], pad: i64, (w, h): (usize, usize)) -> Result<[i64; 4], Fail> {
    let r = [(b[0] - pad).max(0), (b[1] - pad).max(0), (b[2] + pad).min(w as i64), (b[3] + pad).min(h as i64)];
    if r[2] <= r[0] || r[3] <= r[1] {
        return Err(E_GEOMETRY.into()); // the box is off the page
    }
    Ok(r)
}
fn u32s(r: [i64; 4]) -> [u32; 4] {
    r.map(|v| v as u32)
}

// ---------------------------------------------------------------- HTTP

fn phrase(code: u16) -> (&'static str, &'static str) {
    match code {
        100 => ("Continue", "Request received, please continue"),
        200 => ("OK", "Request fulfilled, document follows"),
        400 => ("Bad Request", "Bad request syntax or unsupported method"),
        401 => ("Unauthorized", "No permission -- see authorization schemes"),
        404 => ("Not Found", "Nothing matches the given URI"),
        411 => ("Length Required", "Client must specify Content-Length"),
        413 => ("Request Entity Too Large", "Entity is too large"),
        414 => ("Request-URI Too Long", "URI is too long"),
        415 => ("Unsupported Media Type", "Entity body in unsupported format"),
        431 => (
            "Request Header Fields Too Large",
            "The server is unwilling to process the request because its header fields are too large",
        ),
        500 => ("Internal Server Error", "Server got itself in trouble"),
        501 => ("Not Implemented", "Server does not support this operation"),
        503 => ("Service Unavailable", "The server cannot process the request due to a high load"),
        505 => ("HTTP Version Not Supported", "Cannot fulfill request"),
        _ => ("???", "???"),
    }
}

/// BufferedReader.readline(limit): up to and including b"\n", at most `limit` bytes; short at EOF.
fn readline(r: &mut impl BufRead, limit: usize) -> io::Result<Vec<u8>> {
    let mut line = Vec::new();
    while line.len() < limit {
        let buf = match r.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if buf.is_empty() {
            break;
        }
        let take = buf.len().min(limit - line.len());
        if let Some(i) = buf[..take].iter().position(|&c| c == b'\n') {
            line.extend_from_slice(&buf[..=i]);
            r.consume(i + 1);
            return Ok(line);
        }
        line.extend_from_slice(&buf[..take]);
        r.consume(take);
    }
    Ok(line)
}

/// The headers as http.client.parse_headers + email's compat32 parser see them: lines split on \r\n, \r or \n,
/// the block ends at the first line that is not `name:`, a continuation or "From ", values lstripped of " \t"
/// and rstripped of "\r\n". get() is the first match, case-insensitive.
type Header = (String, String);
struct Headers(Vec<Header>);
impl Headers {
    fn parse(text: &str) -> Self {
        let mut lines = Vec::new();
        let (b, mut start, mut i) = (text.as_bytes(), 0, 0);
        while i < b.len() {
            if b[i] == b'\r' && b.get(i + 1) == Some(&b'\n') {
                i += 1;
            }
            if b[i] == b'\n' || b[i] == b'\r' {
                lines.push(&text[start..=i]);
                start = i + 1;
            }
            i += 1;
        }
        if start < b.len() {
            lines.push(&text[start..]);
        }
        let name_char = |c: char| ('\x21'..='\x39').contains(&c) || ('\x3b'..='\x7e').contains(&c);
        let (mut out, mut cur): (Vec<Header>, Option<Header>) = (Vec::new(), None);
        for line in lines {
            let header = line.starts_with("From ")
                || line.starts_with([' ', '\t'])
                || line.find(|c| !name_char(c)).is_some_and(|i| line[i..].starts_with(':'));
            if !header {
                break;
            }
            if line.starts_with([' ', '\t']) {
                if let Some(c) = cur.as_mut() {
                    c.1.push_str(line);
                }
                continue;
            }
            out.extend(cur.take());
            match line.find(':') {
                Some(i) if i > 0 && !line.starts_with("From ") => {
                    cur = Some((line[..i].into(), line[i + 1..].trim_start_matches([' ', '\t']).into()))
                }
                _ => {} // a unix-from line or a missing name: dropped, as email does
            }
        }
        out.extend(cur);
        for (_, v) in &mut out {
            v.truncate(v.trim_end_matches(['\r', '\n']).len());
        }
        Headers(out)
    }
    fn get(&self, name: &str) -> Option<&str> {
        self.0.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
    /// Python truthiness of headers.get(name).
    fn has(&self, name: &str) -> bool {
        self.get(name).is_some_and(|v| !v.is_empty())
    }
}

/// hmac.compare_digest: time depends on the token's length only.
fn ct_eq(a: &[u8], token: &[u8]) -> bool {
    let mut diff = u8::from(a.len() != token.len());
    let a = if a.len() == token.len() { a } else { token };
    for (x, y) in a.iter().zip(token) {
        diff |= std::hint::black_box(x ^ y);
    }
    diff == 0
}

struct Ctx<B: Backend> {
    b: B,
    s: Settings,
    wd: Watchdog,
    next: AtomicU64,
    slots: Arc<Sem>,
    pending: Arc<Sem>,
    crop_pending: Arc<Sem>,
    decoding: Arc<Sem>, // one page decodes at a time, so waiting requests hold compressed bodies, not pixels
    rendering: Arc<Sem>, // one PDF page is drawn at a time, apart from pictures' decoding and the engine
    engine: Arc<Sem>,
}

#[derive(Default)]
struct St {
    status: u16,
    nbytes: usize,
    page_ms: Option<u64>,
    body_read: bool,
    rotate: Option<u32>,
    // OCRBLAZE_MAX_PENDING / OCRBLAZE_CROP_MAX_PENDING slot, freed after the log line: a shutdown waits for both
    pending: Option<Permit>,
}

struct Conn<'a, B: Backend> {
    c: &'a Ctx<B>,
    sock: TcpStream,
    r: BufReader<TcpStream>,
    version: String, // request_version: "HTTP/0.9" answers carry no status line or headers, as http.server's
    command: String,
}

impl<B: Backend> Conn<'_, B> {
    fn head(&self, out: &mut Vec<u8>, code: u16, msg: &str) {
        if self.version != "HTTP/0.9" {
            out.extend(format!("HTTP/1.1 {code} {msg}\r\n").chars().map(|c| c as u8)); // latin-1
            self.hdr(out, "Server", "ocrblaze "); // server_version + " " + sys_version ("")
            self.hdr(out, "Date", &http_date());
        }
    }
    fn hdr(&self, out: &mut Vec<u8>, k: &str, v: &str) {
        if self.version != "HTTP/0.9" {
            out.extend(format!("{k}: {v}\r\n").bytes());
        }
    }
    fn end(&self, out: &mut Vec<u8>) {
        if self.version != "HTTP/0.9" {
            out.extend(b"\r\n");
        }
    }

    /// BaseHTTPRequestHandler.send_error: an HTML page, never JSON.
    fn send_error(&mut self, code: u16, message: Option<String>, explain: Option<&str>) -> io::Result<()> {
        let (short, long) = phrase(code);
        let message = message.unwrap_or_else(|| short.into());
        let esc = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        let body = format!(
            "<!DOCTYPE HTML>\n<html lang=\"en\">\n    <head>\n        <meta charset=\"utf-8\">\n        \
             <title>Error response</title>\n    </head>\n    <body>\n        <h1>Error response</h1>\n        \
             <p>Error code: {code}</p>\n        <p>Message: {}.</p>\n        <p>Error code explanation: {code} - {}.</p>\n    \
             </body>\n</html>\n",
            esc(&message),
            esc(explain.unwrap_or(long))
        );
        let mut out = Vec::new();
        self.head(&mut out, code, &message);
        self.hdr(&mut out, "Connection", "close");
        self.hdr(&mut out, "Content-Type", "text/html;charset=utf-8");
        self.hdr(&mut out, "Content-Length", &body.len().to_string());
        self.end(&mut out);
        self.sock.write_all(&out)?; // headers, then the body: two writes, as http.server does
        if self.command != "HEAD" {
            self.sock.write_all(body.as_bytes())?;
        }
        Ok(())
    }

    /// the Python reference's _send.
    fn send(&mut self, st: &mut St, status: u16, body: &[u8], ctype: &str, rid: &str) -> io::Result<()> {
        let mut out = Vec::with_capacity(256);
        self.head(&mut out, status, phrase(status).0);
        self.hdr(&mut out, "Content-Type", ctype);
        self.hdr(&mut out, "Content-Length", &body.len().to_string());
        self.hdr(&mut out, "Cache-Control", "no-store");
        self.hdr(&mut out, "X-Request-Id", rid);
        self.hdr(&mut out, "Connection", "close");
        if status == 401 {
            self.hdr(&mut out, "WWW-Authenticate", "Bearer");
        }
        self.end(&mut out);
        self.sock.write_all(&out)?; // a client that hangs up after the headers fails the body write: status stays 0
        self.sock.write_all(body)?;
        st.status = status;
        Ok(())
    }
    fn send_ok(&mut self, st: &mut St, body: &[u8], ctype: &str, rid: &str) -> Result<(), Fail> {
        self.send(st, 200, body, ctype, rid).map_err(|_| Fail::Gone)
    }

    fn one_request(&mut self, id: u64) -> io::Result<()> {
        let line = readline(&mut self.r, MAX_LINE + 1)?;
        if line.len() > MAX_LINE {
            (self.version, self.command) = (String::new(), String::new());
            return self.send_error(414, None, None);
        }
        if line.is_empty() {
            return Ok(());
        }
        let Some((path, headers)) = self.parse_request(&line)? else {
            return Ok(());
        };
        self.c.wd.disarm(id); // the header phase is over
        match self.command.as_str() {
            "GET" | "POST" => self.handle(&path, &headers),
            _ => self.send_error(501, None, None),
        }
    }

    /// BaseHTTPRequestHandler.parse_request (3.12), with the Python reference's 8 KB line and 32-line header limits.
    fn parse_request(&mut self, raw: &[u8]) -> io::Result<Option<(String, Headers)>> {
        self.version = "HTTP/0.9".into();
        let line = latin1(raw);
        let line = line.trim_end_matches(['\r', '\n']);
        let words: Vec<&str> = line.split(py_space).filter(|w| !w.is_empty()).collect();
        if words.is_empty() {
            return Ok(None);
        }
        if words.len() >= 3 {
            let version = words[words.len() - 1];
            let base = version.strip_prefix("HTTP/");
            let nums: Option<Vec<u64>> = base.and_then(|b| {
                let parts: Vec<&str> = b.split('.').collect();
                (parts.len() == 2 && parts.iter().all(|p| py_isdigit(p) && p.chars().count() <= 10))
                    .then(|| parts.iter().map(|p| py_int_digits(p)).collect())?
            });
            match nums.as_deref() {
                None => {
                    self.send_error(400, Some(format!("Bad request version ({})", py_repr(version))), None)?;
                    return Ok(None);
                }
                Some(&[major, _]) if major >= 2 => {
                    self.send_error(505, Some(format!("Invalid HTTP version ({})", base.unwrap())), None)?;
                    return Ok(None);
                }
                _ => self.version = version.into(),
            }
        }
        if !(2..=3).contains(&words.len()) {
            self.send_error(400, Some(format!("Bad request syntax ({})", py_repr(line))), None)?;
            return Ok(None);
        }
        if words.len() == 2 && words[0] != "GET" {
            self.send_error(400, Some(format!("Bad HTTP/0.9 request type ({})", py_repr(words[0]))), None)?;
            return Ok(None);
        }
        self.command = words[0].into();
        let mut path = words[1].to_string();
        if path.starts_with("//") {
            path = format!("/{}", path.trim_start_matches('/')); // gh-87389
        }
        let (mut block, mut count) = (Vec::new(), 0);
        loop {
            let l = readline(&mut self.r, MAX_LINE + 1)?;
            if l.len() > MAX_LINE {
                let explain = format!("got more than {MAX_LINE} bytes when reading header line");
                self.send_error(431, Some("Line too long".into()), Some(&explain))?;
                return Ok(None);
            }
            block.extend_from_slice(&l);
            count += 1; // the blank line counts too: at most 31 header lines
            if count > MAX_HEADERS {
                let explain = format!("got more than {MAX_HEADERS} headers");
                self.send_error(431, Some("Too many headers".into()), Some(&explain))?;
                return Ok(None);
            }
            if l.is_empty() || l == b"\n" || l == b"\r\n" {
                break;
            }
        }
        let headers = Headers::parse(&latin1(&block));
        if py_lower(headers.get("Expect").unwrap_or("")) == "100-continue" && self.version.as_str() >= "HTTP/1.1" {
            self.sock.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        }
        Ok(Some((path, headers)))
    }

    /// the Python reference's _handle: one JSON answer, then exactly one log line (but /health 200).
    fn handle(&mut self, path: &str, h: &Headers) -> io::Result<()> {
        let started = Instant::now();
        let given = h.get("X-Request-Id").unwrap_or("");
        let valid = (1..=64).contains(&given.len())
            && given.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'));
        let rid = if valid { given.to_string() } else { new_rid() };
        let (route, query) = path.split_once('?').unwrap_or((path, ""));
        let verb = self.command.clone();
        let mut st = St::default();
        let res =
            panic::catch_unwind(AssertUnwindSafe(|| self.dispatch(&mut st, &verb, route, query, h, &rid, started)));
        let mut write_err = Ok(());
        match res.unwrap_or(Err(Fail::Internal("panic"))) {
            Ok(()) => {}
            Err(Fail::Ocr(e)) => {
                write_err = self.send(
                    &mut st,
                    e.status,
                    format!("{{\"error\": {}}}", js(e.code, false)).as_bytes(),
                    JSON,
                    &rid,
                );
                // A refusal before the body was read: drain it, so the client reads our status instead of a reset.
                if write_err.is_ok() && !st.body_read && (h.has("Content-Length") || h.has("Transfer-Encoding")) {
                    self.drain();
                }
            }
            Err(Fail::Gone) => st.status = 499,
            Err(Fail::Internal(name)) => {
                // never the message: it can quote the body
                log(format!(
                    "{{\"event\":\"internal_error\",\"rid\":{},\"error\":{}}}",
                    js(&rid, true),
                    js(name, true)
                ));
                write_err = self.send(&mut st, 500, b"{\"error\": \"internal\"}", JSON, &rid);
            }
        }
        if !(route == "/health" && st.status == 200) {
            let opt = |v: Option<u64>| v.map_or("null".into(), |v| v.to_string());
            log(format!(
                "{{\"event\":\"request\",\"rid\":{},\"method\":{},\"path\":{},\"rotate\":{},\"status\":{},\"bytes\":{},\"page_ms\":{},\"total_ms\":{}}}",
                js(&rid, true),
                js(&verb, true),
                js(if ROUTES.contains(&route) { route } else { "-" }, true),
                opt(st.rotate.map(u64::from)),
                st.status,
                st.nbytes,
                opt(st.page_ms),
                ms(started)
            ));
        }
        write_err
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &mut self,
        st: &mut St,
        verb: &str,
        route: &str,
        query: &str,
        h: &Headers,
        rid: &str,
        started: Instant,
    ) -> Result<(), Fail> {
        if verb == "GET" && route == "/health" {
            let ready = self.c.s.token.is_some();
            let body = if ready { r#"{"status": "ready"}"# } else { r#"{"status": "not_ready"}"# };
            return self.send(st, if ready { 200 } else { 503 }, body.as_bytes(), JSON, rid).map_err(|_| Fail::Gone);
        }
        self.authorized(h)?;
        if verb != "POST" || !ROUTES[1..].contains(&route) {
            return Err(OcrError::new(404, "not_found").into());
        }
        match route {
            "/crop" => self.crop(st, query, h, rid),
            "/line" => self.line(st, query, h, rid),
            _ => self.page(st, route, query, h, rid, started),
        }
    }

    /// Every call but /health needs the configured token, compared in constant time.
    fn authorized(&self, h: &Headers) -> Result<(), Fail> {
        let Some(token) = &self.c.s.token else {
            return Err(OcrError::new(503, "not_configured").into());
        };
        let value = h.get("Authorization").unwrap_or("");
        let (scheme, presented) = value.split_once(' ').unwrap_or((value, ""));
        if py_lower(scheme) != "bearer" || !ct_eq(py_strip(presented).as_bytes(), token) {
            return Err(OcrError::new(401, "unauthorized").into());
        }
        Ok(())
    }

    /// ?rotate=90|180|270 (clockwise) as numpy.rot90's k; required on /rotate, optional on /ocr. Nothing else may
    /// be in the query, so a typo is refused rather than read upright.
    fn quarter(st: &mut St, route: &str, query: &str) -> Result<i32, Fail> {
        if query.is_empty() && route == "/ocr" {
            return Ok(0);
        }
        let k = match query.split_once('=') {
            Some(("rotate", "90")) => -1,
            Some(("rotate", "180")) => 2,
            Some(("rotate", "270")) => 1,
            _ => return Err(OcrError::new(400, "bad_rotate").into()),
        };
        st.rotate = query[7..].parse().ok();
        Ok(k)
    }

    /// An /ocr switch such as `channel=red`, alone or beside the other parameters: (the rest of the query, whether
    /// it was asked for).
    fn flag(route: &str, query: &str, flag: &str) -> (String, bool) {
        if route != "/ocr" {
            return (query.to_string(), false);
        }
        let (on, rest): (Vec<&str>, Vec<&str>) = query.split('&').partition(|p| *p == flag);
        if on.len() == 1 {
            (rest.join("&"), true)
        } else {
            (query.to_string(), false) // absent, or repeated: left in the query, so it is refused as bad_rotate
        }
    }

    /// The declared page type and body length, checked before the body is read: 415, then 411, then 400, 413.
    /// `pdf`: this call may send a PDF (/ocr with ?page=N, OCRBLAZE_PDF_MAX_BYTES set), its own size limit.
    fn type_and_length(&self, h: &Headers, pdf: bool) -> Result<(&'static str, usize), Fail> {
        let ctype = py_lower(py_strip(h.get("Content-Type").unwrap_or("").split(';').next().unwrap_or("")));
        let pdf = pdf && self.c.s.pdf_max_bytes > 0 && ctype == PDF;
        let Some(ctype) = TYPES.into_iter().chain(pdf.then_some(PDF)).find(|t| *t == ctype) else {
            return Err(OcrError::new(415, "unsupported_type").into());
        };
        let length = h.get("Content-Length");
        let Some(length) = length.filter(|l| !h.has("Transfer-Encoding") && py_isdigit(l)) else {
            return Err(OcrError::new(411, "length_required").into());
        };
        let length = py_int_digits(length).ok_or(Fail::Internal("ValueError"))?;
        if length == 0 {
            return Err(OcrError::new(400, "bad_image").into());
        }
        if length as i128 > if pdf { self.c.s.pdf_max_bytes } else { self.c.s.max_bytes } as i128 {
            return Err(OcrError::new(413, "too_large").into());
        }
        Ok((ctype, length as usize))
    }

    /// The whole body within OCRBLAZE_BODY_TIMEOUT_S in total: before each read the socket timeout is the time left.
    fn read_body(&mut self, st: &mut St, length: usize) -> Result<Vec<u8>, Fail> {
        let until = after(self.c.s.body_s);
        let (mut body, mut chunk) = (Vec::new(), vec![0u8; 65536]);
        let res = (|| {
            while body.len() < length {
                self.sock.set_read_timeout(Some(left(until).ok_or(Fail::Gone)?)).map_err(|_| Fail::Gone)?;
                match self.r.read(&mut chunk[..(length - body.len()).min(65536)]) {
                    Ok(0) => return Err(Fail::Gone), // the client closed mid-upload
                    Ok(n) => body.extend_from_slice(&chunk[..n]),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => return Err(Fail::Gone),
                }
            }
            Ok(())
        })();
        set_timeout(&self.sock, secs(self.c.s.io_s));
        res?;
        st.body_read = true;
        st.nbytes = length;
        Ok(body)
    }

    /// After answering a request whose body was never read: half-close, then read and drop what the client still
    /// sends (at most twice the body limit, for DRAIN_S). Closing on unread data sends a reset.
    fn drain(&mut self) {
        if self.sock.shutdown(Shutdown::Write).is_err() {
            return;
        }
        let (until, mut budget) = (after(DRAIN_S), 2 * self.c.s.max_bytes.max(self.c.s.pdf_max_bytes));
        let mut chunk = vec![0u8; 65536];
        while budget > 0 {
            let Some(wait) = left(until) else { break };
            let _ = self.sock.set_read_timeout(Some(wait));
            match self.r.read(&mut chunk[..budget.min(65536) as usize]) {
                Ok(0) => break,
                Ok(n) => budget -= n as i64,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
    }

    fn wait(&self, s: &Arc<Sem>, until: Instant) -> Result<Permit, Fail> {
        acquire(s, Some(until)).ok_or(Fail::Ocr(E_BUSY))
    }
    /// The page and its PDF's page count (0 for a picture), decoded under the decoding lock (a PDF page under the
    /// rendering lock: its child may take OCRBLAZE_PDF_TIMEOUT_S, and pictures need not wait for it).
    fn decoded(&self, body: &[u8], src: Src, until: Instant, quarter: i32) -> Result<(B::Page, usize), Fail> {
        let lock = if matches!(src, Src::Pdf(_)) { &self.c.rendering } else { &self.c.decoding };
        let _lock = self.wait(lock, until)?;
        Ok(match src {
            Src::Image(ctype) => (self.c.b.decode(body, ctype, quarter)?, 0),
            Src::Pdf(page) => self.c.b.decode_pdf(body, page, quarter)?,
        })
    }

    /// /ocr and /rotate. A picture that waits for the engine holds only its upload (OCRBLAZE_MAX_BYTES), never pixels:
    /// it is decoded once the engine is its. A PDF page is drawn first and then waits with its pixels (at most
    /// OCRBLAZE_MAX_SIDE squared), so its child never holds the engine. Each wait ends OCRBLAZE_QUEUE_WAIT_S after it
    /// starts.
    fn page(
        &mut self,
        st: &mut St,
        route: &str,
        query: &str,
        h: &Headers,
        rid: &str,
        started: Instant,
    ) -> Result<(), Fail> {
        let (query, pdf_page) = if route == "/ocr" { split_page(query)? } else { (query.to_string(), None) };
        #[cfg(feature = "layout")]
        let (query, layout) = if route == "/ocr" { split_layout(&query)? } else { (query, false) };
        let (query, red) = Self::flag(route, &query, "channel=red");
        let (query, orient) = Self::flag(route, &query, "orient=auto");
        if orient && !query.is_empty() {
            return Err(OcrError::new(400, "bad_rotate").into()); // a turn is either asked for or found, not both
        }
        let quarter = Self::quarter(st, route, &query)?;
        #[cfg(feature = "layout")]
        if layout && orient {
            return Err(OcrError::new(400, "bad_layout").into());
        }
        #[cfg(feature = "layout")]
        if layout && !self.c.b.layout() {
            return Err(OcrError::new(503, "not_configured").into());
        }
        let (ctype, length) = self.type_and_length(h, pdf_page.is_some())?;
        let src = match pdf_page {
            Some(n) if ctype == PDF => Src::Pdf(n),
            None => Src::Image(ctype),
            Some(_) => return Err(OcrError::new(400, "bad_page").into()), // ?page= on a picture
        };
        st.pending = Some(acquire(&self.c.pending, None).ok_or(E_BUSY)?);
        let body = self.read_body(st, length)?;
        let drawn = match src {
            Src::Pdf(_) => Some(self.decoded(&body, src, after(self.c.s.queue_s), quarter)?),
            Src::Image(_) => None,
        };
        let engine = if route == "/rotate" { None } else { Some(self.wait(&self.c.engine, after(self.c.s.queue_s))?) };
        let (page, pages) = match drawn {
            Some(drawn) => drawn,
            None => self.decoded(&body, src, after(self.c.s.queue_s), quarter)?,
        };
        drop(body);
        if route == "/rotate" {
            let jpeg = self.c.b.rotated_jpeg(&page)?; // no engine wait
            return self.send_ok(st, &jpeg, "image/jpeg", rid);
        }
        let t = Instant::now();
        #[cfg(feature = "layout")]
        let (lines, extra) = if layout {
            let (lines, found) = self.c.b.read_layout(&page, red, after(self.c.s.page_s))?;
            ((lines, None), layout_json(&found))
        } else {
            (self.c.b.read(&page, red, orient, after(self.c.s.page_s))?, String::new())
        };
        #[cfg(not(feature = "layout"))]
        let (lines, extra) = (self.c.b.read(&page, red, orient, after(self.c.s.page_s))?, "");
        st.page_ms = Some(ms(t));
        drop(engine);
        let (lines, turn) = lines;
        let (w, h) = match (self.c.b.dims(&page), turn) {
            ((w, h), Some(90 | 270)) => (h, w),
            (wh, _) => wh,
        };
        let lines: Vec<String> = lines
            .iter()
            .map(|l| {
                let pts: Vec<String> = l.bx.iter().map(|[x, y]| format!("[{}, {}]", pyf(*x), pyf(*y))).collect();
                format!(
                    "{{\"text\": {}, \"box\": [{}], \"score\": {}}}",
                    js(&l.text, false),
                    pts.join(", "),
                    pyf(l.score)
                )
            })
            .collect();
        let mut of = match src {
            Src::Pdf(n) => format!(", \"page\": {n}, \"pages\": {pages}"),
            Src::Image(_) => String::new(),
        };
        if orient {
            of += &format!(", \"rotate\": {}", turn.map_or("null".to_string(), |t| t.to_string()));
        }
        let body = format!(
            "{{\"lines\": [{}]{extra}, \"width\": {w}, \"height\": {h}{of}, \"model\": {}, \"latency_ms\": {}}}",
            lines.join(", "),
            js(model_id(), false),
            ms(started)
        );
        self.send_ok(st, body.as_bytes(), JSON, rid)
    }

    /// /crop: the page decodes once (under the decoding lock), then every box is cut from it; no engine wait.
    /// Crops wait apart from pages (OCRBLAZE_CROP_MAX_PENDING), so a burst of crops can't make page reads answer busy.
    fn crop(&mut self, st: &mut St, query: &str, h: &Headers, rid: &str) -> Result<(), Fail> {
        let (boxes, redact) = crop_geometry(query)?;
        let (ctype, length) = self.type_and_length(h, false)?;
        st.pending = Some(acquire(&self.c.crop_pending, None).ok_or(E_BUSY)?);
        let body = self.read_body(st, length)?;
        let until = after(self.c.s.queue_s);
        let pngs = {
            let _lock = self.wait(&self.c.decoding, until)?;
            let page = self.c.b.decode(&body, ctype, 0)?;
            drop(body);
            let dims = self.c.b.dims(&page);
            let mut pngs = Vec::with_capacity(boxes.len());
            for b in &boxes {
                let r = clip(*b, CROP_PAD_MIN.max((b[3] - b[1]) / 8), dims)?;
                let rel: Vec<[u32; 4]> = redact
                    .iter()
                    .map(|d| {
                        [d[0].max(r[0]) - r[0], d[1].max(r[1]) - r[1], d[2].min(r[2]) - r[0], d[3].min(r[3]) - r[1]]
                    })
                    .filter(|a| a[2] > a[0] && a[3] > a[1])
                    .map(u32s)
                    .collect();
                pngs.push(self.c.b.crop_png(&page, u32s(r), &rel)?);
            }
            pngs
        };
        if pngs.len() > 1 {
            let list: Vec<String> = pngs.iter().map(|p| format!("\"{}\"", b64(p))).collect();
            return self.send_ok(st, format!("{{\"crops\": [{}]}}", list.join(", ")).as_bytes(), JSON, rid);
        }
        self.send_ok(st, &pngs[0], "image/png", rid)
    }

    /// /line: decode as /ocr does, cut the box with a quarter of its height around it, read it with the recogniser.
    fn line(&mut self, st: &mut St, query: &str, h: &Headers, rid: &str) -> Result<(), Fail> {
        let b = line_geometry(query)?;
        let (ctype, length) = self.type_and_length(h, false)?;
        st.pending = Some(acquire(&self.c.pending, None).ok_or(E_BUSY)?);
        let body = self.read_body(st, length)?;
        let engine = self.wait(&self.c.engine, after(self.c.s.queue_s))?;
        let (page, _) = self.decoded(&body, Src::Image(ctype), after(self.c.s.queue_s), 0)?;
        drop(body);
        // LINE_PAD 0.25: measured on real scans (0.15 to 0.35 kept the vowel sign above or below the line)
        let pad = CROP_PAD_MIN.max(((b[3] - b[1]) as f64 * 0.25).round_ties_even() as i64);
        let r = clip(b, pad, self.c.b.dims(&page))?;
        let (text, score) = self.c.b.line(&page, u32s(r))?;
        drop(engine);
        let body = format!(
            "{{\"text\": {}, \"score\": {}, \"model\": {}}}",
            js(&text, false),
            pyf(score),
            js(model_id(), false)
        );
        self.send_ok(st, body.as_bytes(), JSON, rid)
    }
}

const JSON: &str = "application/json; charset=utf-8";

/// What a body is: a picture of a declared type, or one page (from 1) of a PDF.
#[derive(Clone, Copy)]
enum Src {
    Image(&'static str),
    Pdf(usize),
}

/// /ocr's query without its `page=N` (1 to 99999), and N. Twice, empty, zero or not digits: 400 bad_page.
fn split_page(query: &str) -> Result<(String, Option<usize>), Fail> {
    let (pages, rest): (Vec<&str>, Vec<&str>) = query.split('&').partition(|p| p.starts_with("page="));
    let page = match pages.as_slice() {
        [] => return Ok((query.to_string(), None)),
        [p] => &p[5..],
        _ => return Err(OcrError::new(400, "bad_page").into()),
    };
    if page.is_empty() || page.len() > MAX_PAGE_DIGITS || !page.bytes().all(|c| c.is_ascii_digit()) {
        return Err(OcrError::new(400, "bad_page").into());
    }
    match page.parse::<usize>() {
        Ok(n) if n > 0 => Ok((rest.join("&"), Some(n))),
        _ => Err(OcrError::new(400, "bad_page").into()),
    }
}

/// /ocr's query without its `layout=1`, and whether it was there. Twice or any other value: 400 bad_layout.
#[cfg(feature = "layout")]
fn split_layout(query: &str) -> Result<(String, bool), Fail> {
    let (asked, rest): (Vec<&str>, Vec<&str>) = query.split('&').partition(|p| p.starts_with("layout="));
    match asked.as_slice() {
        [] => Ok((query.to_string(), false)),
        ["layout=1"] => Ok((rest.join("&"), true)),
        _ => Err(OcrError::new(400, "bad_layout").into()),
    }
}

/// `, "blocks": [...], "tables": [...]`, as json.dumps writes them.
#[cfg(feature = "layout")]
fn layout_json(l: &crate::layout::Layout) -> String {
    let bx = |b: &[f64; 4]| format!("[{}]", b.map(pyf).join(", "));
    let blocks: Vec<String> = l
        .blocks
        .iter()
        .map(|b| {
            let lines: Vec<String> = b.lines.iter().map(usize::to_string).collect();
            format!(
                "{{\"type\": {}, \"box\": {}, \"score\": {}, \"lines\": [{}]}}",
                js(b.kind, false),
                bx(&b.bbox),
                b.score.map_or("null".into(), pyf),
                lines.join(", ")
            )
        })
        .collect();
    let tables: Vec<String> = l
        .tables
        .iter()
        .map(|t| {
            let cells: Vec<String> = t
                .cells
                .iter()
                .map(|c| {
                    format!(
                        "{{\"row\": {}, \"col\": {}, \"rowspan\": {}, \"colspan\": {}, \"box\": {}, \"text\": {}}}",
                        c.row,
                        c.col,
                        c.rowspan,
                        c.colspan,
                        c.bbox.as_ref().map_or("null".into(), bx),
                        js(&c.text, false)
                    )
                })
                .collect();
            format!(
                "{{\"box\": {}, \"rows\": {}, \"cols\": {}, \"cells\": [{}], \"html\": {}, \"markdown\": {}}}",
                bx(&t.bbox),
                t.rows,
                t.cols,
                cells.join(", "),
                js(&t.html, false),
                js(&t.markdown, false)
            )
        })
        .collect();
    format!(", \"blocks\": [{}], \"tables\": [{}]", blocks.join(", "), tables.join(", "))
}

fn connection<B: Backend>(c: &Ctx<B>, sock: TcpStream) {
    set_timeout(&sock, secs(c.s.io_s)); // every socket read and write unless a phase sets less
    let id = c.next.fetch_add(1, SeqCst);
    c.wd.arm(id, &sock, c.s.header_s);
    if let Ok(read_half) = sock.try_clone() {
        let mut k = Conn {
            c,
            r: BufReader::with_capacity(8192, read_half),
            sock,
            version: String::new(),
            command: String::new(),
        };
        let _ = k.one_request(id); // one request per connection
        c.wd.disarm(id);
        let _ = k.sock.shutdown(Shutdown::Write);
    }
}

// ---------------------------------------------------------------- serve

mod sys {
    #[repr(C)]
    pub struct PollFd {
        pub fd: i32,
        pub events: i16,
        pub revents: i16,
    }
    #[cfg(target_os = "linux")]
    pub type Nfds = std::os::raw::c_ulong;
    #[cfg(not(target_os = "linux"))]
    pub type Nfds = std::os::raw::c_uint;
    extern "C" {
        pub fn poll(fds: *mut PollFd, n: Nfds, timeout_ms: i32) -> i32;
        pub fn signal(sig: i32, handler: usize) -> usize;
    }
}

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn on_signal(_: i32) {
    STOP.store(true, SeqCst);
}
thread_local!(static IN_HANDLER: Cell<bool> = const { Cell::new(false) });

/// Reads the OCRBLAZE_* settings, builds the backend (timed as the ready line's load_s), binds, logs ready and
/// serves until SIGTERM or SIGINT; then stops accepting and gives requests holding a body up to 10 s to be answered.
pub fn serve<B: Backend>(build: impl FnOnce() -> B) -> io::Result<()> {
    let s = Settings::from_env();
    let t = Instant::now();
    let b = build();
    let port =
        u16::try_from(s.port).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "port must be 0-65535"))?;
    // TCPServer is AF_INET: IPv4 only; "" is INADDR_ANY.
    let host = if s.host.is_empty() { "0.0.0.0" } else { s.host.as_str() };
    let addr = (host, port).to_socket_addrs()?.find(|a| a.is_ipv4());
    let listener = TcpListener::bind(addr.ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no IPv4 address"))?)?;
    let token_note = if s.token.is_some() { "configured" } else { "not_configured: every /ocr call is refused" };
    log(format!(
        "{{\"event\":\"ready\",\"model\":{},\"listen\":{},\"load_s\":{},\"max_side\":{},\"det_max_side\":{},\"max_pixels\":{},\"threads\":{},\"token\":{}}}",
        js(model_id(), true),
        js(&format!("{}:{}", s.host, s.port), true),
        pyf((t.elapsed().as_secs_f64() * 10.0).round_ties_even() / 10.0),
        s.max_side,
        s.det_max_side,
        s.max_pixels,
        s.threads,
        js(token_note, true)
    ));
    let ctx = Arc::new(Ctx {
        slots: sem(s.max_connections),
        pending: sem(s.max_pending),
        crop_pending: sem(s.crop_max_pending),
        decoding: sem(1),
        rendering: sem(1),
        engine: sem(1),
        wd: Watchdog::default(),
        next: AtomicU64::new(0),
        b,
        s,
    });
    // docker stop (SIGTERM) or ^C: stop accepting, then let pages already being read be answered.
    unsafe {
        sys::signal(15, on_signal as extern "C" fn(i32) as usize);
        sys::signal(2, on_signal as extern "C" fn(i32) as usize);
    }
    // A handler panic is answered 500 and logged as internal_error; its message (which can quote data) is not printed.
    let default_hook = panic::take_hook();
    panic::set_hook(Box::new(move |info| {
        if !IN_HANDLER.with(Cell::get) {
            default_hook(info)
        }
    }));
    let wd = ctx.clone();
    thread::spawn(move || wd.wd.run());
    while !STOP.load(SeqCst) {
        let mut p = sys::PollFd { fd: listener.as_raw_fd(), events: 1, revents: 0 }; // POLLIN
        let ready = unsafe { sys::poll(&mut p, 1, 500) };
        if STOP.load(SeqCst) {
            break;
        }
        if ready <= 0 {
            continue;
        }
        let Ok((sock, _)) = listener.accept() else {
            continue;
        };
        // Before a thread exists: past OCRBLAZE_MAX_CONNECTIONS, answer busy from the accept loop and close.
        let Some(slot) = acquire(&ctx.slots, None) else {
            let _ = sock.set_write_timeout(Some(Duration::from_millis(200)));
            let _ = (&sock).write_all(BUSY);
            let _ = sock.shutdown(Shutdown::Write);
            continue;
        };
        let c = ctx.clone();
        let _ = thread::Builder::new().spawn(move || {
            IN_HANDLER.with(|f| f.set(true));
            connection(&c, sock);
            drop(slot);
        });
    }
    drop(listener);
    let until = after(10.0);
    let mut held = Vec::new();
    for (sem, n) in [(&ctx.pending, ctx.s.max_pending), (&ctx.crop_pending, ctx.s.crop_max_pending)] {
        for _ in 0..n {
            match acquire(sem, Some(until)) {
                Some(p) => held.push(p),
                None => break,
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_formatting() {
        for (x, want) in [
            (0.0, "0.0"),
            (12.0, "12.0"),
            (0.9871, "0.9871"),
            (0.0001, "0.0001"),
            (1e-5, "1e-05"),
            (-2.5, "-2.5"),
            (1e16, "1e+16"),
            (1234567890123456.0, "1234567890123456.0"),
            (12345678901234567.0, "1.2345678901234568e+16"),
            (0.1 + 0.2, "0.30000000000000004"),
            (5e-324, "5e-324"),
            (123.4, "123.4"),
            (-0.0, "-0.0"),
        ] {
            assert_eq!(pyf(x), want);
        }
        assert_eq!(js("a\"\\\n\x01\u{7f}न", false), "\"a\\\"\\\\\\n\\u0001\u{7f}न\"");
        assert_eq!(js("\u{7f}न😀", true), "\"\\u007f\\u0928\\ud83d\\ude00\"");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a'\"\t\u{85}\u{e9}"), "'a\\'\"\\t\\x85\u{e9}'");
        assert_eq!(b64(b"ab"), "YWI=");
        assert_eq!(b64(b"abcd"), "YWJjZA==");
    }

    #[test]
    fn geometry_like_urllib() {
        assert!(matches!(parse_box("1,1,50,50"), Ok([1, 1, 50, 50])));
        assert!(matches!(parse_box(&unquote_plus("%E0%A5%A7,1,50,50")), Ok([1, 1, 50, 50]))); // Devanagari 1
        assert!(matches!(parse_box("\u{b9},1,50,50"), Err(Fail::Internal("ValueError")))); // superscript: int() fails
        assert!(matches!(parse_box("1234567,1,9999999,50"), Err(Fail::Ocr(_))));
        assert!(matches!(parse_box("50,1,1,50"), Err(Fail::Ocr(_))));
        assert_eq!(unquote_plus("a+b%2C%zz%4"), "a b,%zz%4");
        assert!(
            parse_qs("box=1&", 4).is_none() && parse_qs("box", 4).is_none() && parse_qs("a=1&b=2&c=3", 2).is_none()
        );
        assert_eq!(parse_qs("box=&box=2", 4).unwrap(), vec![("box".to_string(), vec![String::new(), "2".into()])]);
        assert!(crop_geometry("box=1,1,5,5&redact=").is_ok());
        assert!(crop_geometry("box=1,1,5,5&redact=1,1,2,2&redact=").is_err());
        assert!(line_geometry("box=1,1,5,5&box=1,1,5,5").is_err());
    }

    #[test]
    fn pdf_page_query() {
        let ok = |q: &str| split_page(q).ok();
        assert_eq!(ok(""), Some((String::new(), None)));
        assert_eq!(ok("rotate=90"), Some(("rotate=90".into(), None)));
        assert_eq!(ok("page=3"), Some((String::new(), Some(3))));
        assert_eq!(ok("page=12&rotate=180"), Some(("rotate=180".into(), Some(12))));
        assert_eq!(ok("rotate=270&page=1"), Some(("rotate=270".into(), Some(1))));
        for bad in ["page=", "page=0", "page=-1", "page=1.5", "page=100000", "page=1&page=2", "page=%31"] {
            assert!(ok(bad).is_none(), "{bad}");
        }
    }

    #[cfg(feature = "layout")]
    #[test]
    fn layout_query() {
        let ok = |q: &str| split_layout(q).ok();
        assert_eq!(ok(""), Some((String::new(), false)));
        assert_eq!(ok("layout=1"), Some((String::new(), true)));
        assert_eq!(ok("rotate=90&layout=1&channel=red"), Some(("rotate=90&channel=red".into(), true)));
        for bad in ["layout=", "layout=0", "layout=true", "layout=1&layout=1", "layout=%31"] {
            assert!(ok(bad).is_none(), "{bad}");
        }
    }

    /// /ocr?layout=1: refused until configured, then the lines plus blocks and tables; nothing else changes.
    #[cfg(feature = "layout")]
    #[test]
    fn layout_answers() {
        use crate::layout::{Block, Cell, Layout, Table};
        struct Lay(bool);
        impl Backend for Lay {
            type Page = ();
            fn decode(&self, _: &[u8], _: &str, _: i32) -> Result<(), OcrError> {
                Ok(())
            }
            fn dims(&self, _: &()) -> (usize, usize) {
                (10, 20)
            }
            fn read(&self, _: &(), red: bool, _: bool, _: Instant) -> Result<(Vec<Line>, Option<u16>), OcrError> {
                Ok((vec![Line { text: if red { "r" } else { "a" }.into(), bx: [[1.0, 2.0]; 4], score: 0.5 }], None))
            }
            fn line(&self, _: &(), _: [u32; 4]) -> Result<(String, f64), OcrError> {
                Ok((String::new(), 0.0))
            }
            fn rotated_jpeg(&self, _: &()) -> Result<Vec<u8>, OcrError> {
                Ok(vec![])
            }
            fn crop_png(&self, _: &(), _: [u32; 4], _: &[[u32; 4]]) -> Result<Vec<u8>, OcrError> {
                Ok(vec![])
            }
            fn layout(&self) -> bool {
                self.0
            }
            fn read_layout(&self, p: &(), red: bool, until: Instant) -> Result<(Vec<Line>, Layout), OcrError> {
                let cell = Cell { row: 0, col: 0, rowspan: 1, colspan: 2, bbox: None, text: "a".into() };
                let table = Table {
                    bbox: [0.0, 1.5, 10.0, 20.0],
                    rows: 1,
                    cols: 2,
                    cells: vec![cell],
                    html: "<table><tr><td colspan=\"2\">a</td></tr></table>".into(),
                    markdown: "| a |  |\n| --- | --- |".into(),
                };
                let blocks = vec![
                    Block { kind: "table", bbox: [0.0, 1.5, 10.0, 20.0], score: Some(0.9731), lines: vec![0] },
                    Block { kind: "text", bbox: [1.0, 2.0, 1.0, 2.0], score: None, lines: vec![] },
                ];
                Ok((self.read(p, red, false, until)?.0, Layout { blocks, tables: vec![table] }))
            }
        }
        let body = |out: String| out.split("\r\n\r\n").nth(1).unwrap_or_default().to_string();
        let (_, post) = test_server(Lay(false), test_settings(&"t".repeat(TOKEN_MIN)));
        assert_eq!(body(post("/ocr?layout=1", "image/png").join().unwrap()), r#"{"error": "not_configured"}"#);
        assert_eq!(body(post("/ocr?layout=2", "image/png").join().unwrap()), r#"{"error": "bad_layout"}"#);
        let plain = body(post("/ocr?channel=red", "image/png").join().unwrap());
        assert!(plain.starts_with(r#"{"lines": [{"text": "r", "box": [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]], "score": 0.5}], "width": 10, "height": 20, "model": "#), "{plain}");
        let (_, post) = test_server(Lay(true), test_settings(&"t".repeat(TOKEN_MIN)));
        let got = body(post("/ocr?layout=1&channel=red&rotate=90", "image/png").join().unwrap());
        let want = concat!(
            r#"{"lines": [{"text": "r", "box": [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]], "score": 0.5}], "#,
            r#""blocks": [{"type": "table", "box": [0.0, 1.5, 10.0, 20.0], "score": 0.9731, "lines": [0]}, "#,
            r#"{"type": "text", "box": [1.0, 2.0, 1.0, 2.0], "score": null, "lines": []}], "#,
            r#""tables": [{"box": [0.0, 1.5, 10.0, 20.0], "rows": 1, "cols": 2, "cells": [{"row": 0, "col": 0, "#,
            r#""rowspan": 1, "colspan": 2, "box": null, "text": "a"}], "html": "<table><tr><td colspan=\"2\">a</td></tr></table>", "#,
            r#""markdown": "| a |  |\n| --- | --- |"}], "width": 10, "height": 20, "model": "#
        );
        assert!(got.starts_with(want), "{got}");
        assert_eq!(body(post("/ocr?layout=1&layout=1", "image/png").join().unwrap()), r#"{"error": "bad_layout"}"#);
        assert_eq!(body(post("/ocr?layout=1&orient=auto", "image/png").join().unwrap()), r#"{"error": "bad_layout"}"#);
        assert_eq!(body(post("/rotate?rotate=90&layout=1", "image/png").join().unwrap()), r#"{"error": "bad_rotate"}"#);
    }

    /// MAX_PENDING 2: the page that waits for the engine holds its upload, and is decoded only when its turn comes.
    #[test]
    fn a_waiting_page_is_not_decoded() {
        #[derive(Default)]
        struct Held {
            decodes: AtomicU64,
            reads: AtomicU64,
            open: Mutex<bool>,
            cv: Condvar,
        }
        impl Backend for Held {
            type Page = ();
            fn decode(&self, _: &[u8], _: &str, _: i32) -> Result<(), OcrError> {
                self.decodes.fetch_add(1, SeqCst);
                Ok(())
            }
            fn dims(&self, _: &()) -> (usize, usize) {
                (1, 1)
            }
            fn read(&self, _: &(), _: bool, _: bool, _: Instant) -> Result<(Vec<Line>, Option<u16>), OcrError> {
                self.reads.fetch_add(1, SeqCst);
                let mut open = self.open.lock().unwrap();
                while !*open {
                    open = self.cv.wait(open).unwrap();
                }
                Ok((vec![], None))
            }
            fn line(&self, _: &(), _: [u32; 4]) -> Result<(String, f64), OcrError> {
                Ok((String::new(), 0.0))
            }
            fn rotated_jpeg(&self, _: &()) -> Result<Vec<u8>, OcrError> {
                Ok(vec![])
            }
            fn crop_png(&self, _: &(), _: [u32; 4], _: &[[u32; 4]]) -> Result<Vec<u8>, OcrError> {
                Ok(vec![])
            }
        }
        let token = "t".repeat(TOKEN_MIN);
        let s = Settings {
            host: String::new(),
            port: 0,
            threads: 1,
            max_side: 2000,
            det_max_side: 0,
            max_bytes: 1024,
            pdf_max_bytes: 0,
            max_pixels: 1,
            header_s: 5.0,
            body_s: 5.0,
            io_s: 10.0,
            queue_s: 15.0,
            page_s: 12.0,
            max_pending: 2,
            crop_max_pending: 1,
            max_connections: 4,
            token: Some(token.clone().into_bytes()),
        };
        let ctx = Arc::new(Ctx {
            b: Held::default(),
            slots: sem(4),
            pending: sem(s.max_pending),
            crop_pending: sem(1),
            decoding: sem(1),
            rendering: sem(1),
            engine: sem(1),
            wd: Watchdog::default(),
            next: AtomicU64::new(0),
            s,
        });
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let c = ctx.clone();
        thread::spawn(move || {
            for sock in listener.incoming().flatten() {
                let c = c.clone();
                thread::spawn(move || connection(&c, sock));
            }
        });
        let post = || {
            let token = token.clone();
            thread::spawn(move || {
                let mut s = TcpStream::connect(addr).unwrap();
                let head = format!(
                    "POST /ocr HTTP/1.1\r\nAuthorization: Bearer {token}\r\nContent-Type: image/png\r\nContent-Length: 3\r\n\r\nabc"
                );
                s.write_all(head.as_bytes()).unwrap();
                let mut out = String::new();
                s.read_to_string(&mut out).unwrap();
                out
            })
        };
        let first = post();
        let until = after(5.0);
        while ctx.b.reads.load(SeqCst) == 0 {
            assert!(left(until).is_some(), "the first page never reached the engine");
            thread::sleep(Duration::from_millis(10));
        }
        let second = post();
        thread::sleep(Duration::from_millis(500));
        assert_eq!(ctx.b.decodes.load(SeqCst), 1, "the waiting page was decoded while the first was read");
        *ctx.b.open.lock().unwrap() = true;
        ctx.b.cv.notify_all();
        for r in [first, second] {
            assert!(r.join().unwrap().starts_with("HTTP/1.1 200 "));
        }
        assert_eq!(ctx.b.decodes.load(SeqCst), 2);
    }

    /// Settings for the tests' servers: one engine, two pages waiting, PDFs up to 1 KiB.
    fn test_settings(token: &str) -> Settings {
        Settings {
            host: String::new(),
            port: 0,
            threads: 1,
            max_side: 2000,
            det_max_side: 0,
            max_bytes: 1024,
            pdf_max_bytes: 1024,
            max_pixels: 1,
            header_s: 5.0,
            body_s: 5.0,
            io_s: 10.0,
            queue_s: 15.0,
            page_s: 12.0,
            max_pending: 2,
            crop_max_pending: 1,
            max_connections: 4,
            token: Some(token.as_bytes().to_vec()),
        }
    }

    /// Serves `b` on a local port; posts `body` as `ctype` to `path` on its own thread, giving back the answer.
    fn test_server<B: Backend + Send + Sync + 'static>(
        b: B,
        s: Settings,
    ) -> (Arc<Ctx<B>>, impl Fn(&str, &str) -> thread::JoinHandle<String>) {
        let token = String::from_utf8(s.token.clone().unwrap()).unwrap();
        let ctx = Arc::new(Ctx {
            b,
            slots: sem(4),
            pending: sem(s.max_pending),
            crop_pending: sem(1),
            decoding: sem(1),
            rendering: sem(1),
            engine: sem(1),
            wd: Watchdog::default(),
            next: AtomicU64::new(0),
            s,
        });
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let c = ctx.clone();
        thread::spawn(move || {
            for sock in listener.incoming().flatten() {
                let c = c.clone();
                thread::spawn(move || connection(&c, sock));
            }
        });
        let post = move |path: &str, ctype: &str| {
            let head = format!(
                "POST {path} HTTP/1.1\r\nAuthorization: Bearer {token}\r\nContent-Type: {ctype}\r\nContent-Length: 3\r\n\r\nabc"
            );
            thread::spawn(move || {
                let mut s = TcpStream::connect(addr).unwrap();
                s.write_all(head.as_bytes()).unwrap();
                let mut out = String::new();
                s.read_to_string(&mut out).unwrap();
                out
            })
        };
        (ctx, post)
    }

    /// A PDF page is drawn without the engine (its child may take OCRBLAZE_PDF_TIMEOUT_S): a picture sent meanwhile
    /// is read at once. Audit 2026-12-11: a 3.5 KB PDF held the engine for the child's whole time limit.
    #[test]
    fn a_pdf_is_drawn_without_holding_the_engine() {
        #[derive(Default)]
        struct Gate {
            drawing: AtomicBool,
            reads: AtomicU64,
            open: Mutex<bool>,
            cv: Condvar,
        }
        impl Backend for Gate {
            type Page = ();
            fn decode(&self, _: &[u8], _: &str, _: i32) -> Result<(), OcrError> {
                Ok(())
            }
            fn decode_pdf(&self, _: &[u8], _: usize, _: i32) -> Result<((), usize), OcrError> {
                self.drawing.store(true, SeqCst);
                let mut open = self.open.lock().unwrap();
                while !*open {
                    open = self.cv.wait(open).unwrap();
                }
                Ok(((), 1))
            }
            fn dims(&self, _: &()) -> (usize, usize) {
                (1, 1)
            }
            fn read(&self, _: &(), _: bool, _: bool, _: Instant) -> Result<(Vec<Line>, Option<u16>), OcrError> {
                self.reads.fetch_add(1, SeqCst);
                Ok((vec![], None))
            }
            fn line(&self, _: &(), _: [u32; 4]) -> Result<(String, f64), OcrError> {
                Ok((String::new(), 0.0))
            }
            fn rotated_jpeg(&self, _: &()) -> Result<Vec<u8>, OcrError> {
                Ok(vec![])
            }
            fn crop_png(&self, _: &(), _: [u32; 4], _: &[[u32; 4]]) -> Result<Vec<u8>, OcrError> {
                Ok(vec![])
            }
        }
        let (ctx, post) = test_server(Gate::default(), test_settings(&"t".repeat(TOKEN_MIN)));
        let pdf = post("/ocr?page=1", PDF);
        let until = after(5.0);
        while !ctx.b.drawing.load(SeqCst) {
            assert!(left(until).is_some(), "the PDF page was never drawn");
            thread::sleep(Duration::from_millis(10));
        }
        let picture = post("/ocr", "image/png");
        let read = picture.join().unwrap();
        assert!(read.starts_with("HTTP/1.1 200 "), "{read}");
        assert_eq!(ctx.b.reads.load(SeqCst), 1);
        *ctx.b.open.lock().unwrap() = true;
        ctx.b.cv.notify_all();
        assert!(pdf.join().unwrap().starts_with("HTTP/1.1 200 "));
    }

    /// The engine reads a page until OCRBLAZE_PAGE_TIMEOUT_S after it starts, then gives up on it (400
    /// page_too_slow), so one dense page can't keep everyone else waiting past OCRBLAZE_QUEUE_WAIT_S.
    #[test]
    fn a_page_is_read_until_its_time_limit() {
        #[derive(Default)]
        struct Slow {
            left: Mutex<Option<Duration>>,
        }
        impl Backend for Slow {
            type Page = ();
            fn decode(&self, _: &[u8], _: &str, _: i32) -> Result<(), OcrError> {
                Ok(())
            }
            fn dims(&self, _: &()) -> (usize, usize) {
                (1, 1)
            }
            fn read(&self, _: &(), _: bool, _: bool, until: Instant) -> Result<(Vec<Line>, Option<u16>), OcrError> {
                *self.left.lock().unwrap() = left(until);
                Err(OcrError::new(400, "page_too_slow"))
            }
            fn line(&self, _: &(), _: [u32; 4]) -> Result<(String, f64), OcrError> {
                Ok((String::new(), 0.0))
            }
            fn rotated_jpeg(&self, _: &()) -> Result<Vec<u8>, OcrError> {
                Ok(vec![])
            }
            fn crop_png(&self, _: &(), _: [u32; 4], _: &[[u32; 4]]) -> Result<Vec<u8>, OcrError> {
                Ok(vec![])
            }
        }
        let mut s = test_settings(&"t".repeat(TOKEN_MIN));
        s.page_s = 2.0;
        let (ctx, post) = test_server(Slow::default(), s);
        let out = post("/ocr", "image/png").join().unwrap();
        assert!(out.starts_with("HTTP/1.1 400 ") && out.contains("page_too_slow"), "{out}");
        let given = ctx.b.left.lock().unwrap().expect("a time limit");
        assert!(given > Duration::from_millis(1500) && given <= Duration::from_secs(2), "{given:?}");
    }

    #[test]
    fn headers_like_email() {
        let h = Headers::parse("A: 1\rAuthorization:  Bearer x \r\nB: x\r\n y\r\nBad Name: z\r\nC: 3\r\n\r\n");
        assert_eq!(h.get("authorization"), Some("Bearer x "));
        assert_eq!(h.get("b"), Some("x\r\n y"));
        assert_eq!(h.get("c"), None);
    }
}
