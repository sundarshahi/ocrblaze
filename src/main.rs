//! ocrblaze: the HTTP OCR server (README.md, "Server"). Settings are OCRBLAZE_* environment variables.
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[cfg(feature = "pdf")]
mod sandbox;

use ocrblaze::{
    cvimg, decode,
    server::{self, env_int, js, Backend, Line, OcrError},
    Config, Img, Ocr,
};

const CROP_MAX_WIDTH: usize = 640;
const INTERNAL: OcrError = OcrError::new(500, "internal");
const HELP: &str = "ocrblaze: PaddleOCR (PP-OCRv5) over HTTP

Usage:
  ocrblaze                 serve (settings: OCRBLAZE_* environment variables, README.md)
  ocrblaze --health        exit 0 if this machine's server answers GET /health with 200
  ocrblaze --bench FILE..  read each page once (a PDF: page 1), print one JSON line per page (size, ms, CPU ms,
                           memory, lines; OCRBLAZE_BENCH_LAYOUT=1: as /ocr?layout=1, with block and table counts)
  ocrblaze --memory-peak   print this container's cgroup memory peak in bytes
  ocrblaze --rss-peak      print the peak resident memory (VmHWM) of this container's server (pid 1) in bytes
  ocrblaze --help | --version";

struct Server {
    ocr: Mutex<Ocr>,
    #[cfg(feature = "layout")]
    layout: Option<std::path::PathBuf>,
    max_side: usize,
    max_pixels: u64,
    max_decode: u64,
    #[cfg(feature = "pdf")]
    pdf: sandbox::Limits,
}

impl Server {
    fn load() -> Server {
        let libs = std::env::var("OCRBLAZE_IMAGE_LIBS").unwrap_or_else(|_| "/opt/ocrblaze/image-libs".into());
        decode::init(&libs).unwrap_or_else(|e| fatal(&format!("image libraries (OCRBLAZE_IMAGE_LIBS): {e}")));
        let mut config =
            Config::new(std::env::var("OCRBLAZE_MODEL_DIR").unwrap_or_else(|_| "/opt/ocrblaze/models".into()));
        if let Ok(rec) = std::env::var("OCRBLAZE_RECOGNIZER") {
            config.recognizer = rec;
        }
        config.threads = env_int("OCRBLAZE_THREADS", 2).max(1) as usize;
        config.tile = match env_int("OCRBLAZE_DET_TILE", config.tile as i64) {
            0 => 0, // the whole detector
            t => t.max(32) as usize,
        };
        config.det_max_side = env_int("OCRBLAZE_DET_MAX_SIDE", 0).max(0) as usize;
        #[cfg(feature = "layout")]
        {
            config.layout_dir = std::env::var_os("OCRBLAZE_LAYOUT_DIR").filter(|d| !d.is_empty()).map(Into::into);
            config.max_tables = env_int("OCRBLAZE_LAYOUT_MAX_TABLES", 8).max(0) as usize;
            for f in config.layout_dir.iter().flat_map(|d| [d.join("layout.onnx"), d.join("table.onnx")]) {
                if !f.is_file() {
                    fatal(&format!("OCRBLAZE_LAYOUT_DIR: no {}", f.display()));
                }
            }
        }
        #[cfg(feature = "layout")]
        let layout = config.layout_dir.clone();
        #[cfg(target_os = "linux")]
        let dir = config.models_dir.clone();
        let ocr = Ocr::new(config).unwrap_or_else(|e| fatal(&e.to_string()));
        #[cfg(target_os = "linux")]
        uncache(&dir);
        trim();
        Server {
            ocr: Mutex::new(ocr),
            #[cfg(feature = "layout")]
            layout,
            max_side: env_int("OCRBLAZE_MAX_SIDE", 2000) as usize,
            max_pixels: env_int("OCRBLAZE_MAX_PIXELS", 4_500_000) as u64,
            max_decode: (env_int("OCRBLAZE_DECODE_MEMORY_MB", 0).max(0) as u64) << 20,
            #[cfg(feature = "pdf")]
            pdf: sandbox::Limits::from_env(),
        }
    }

    fn ocr(&self) -> std::sync::MutexGuard<'_, Ocr> {
        self.ocr.lock().unwrap_or_else(|e| e.into_inner()) // server.rs serialises calls; never contended
    }
}

/// ONNX Runtime has parsed the model files: their pages in the file cache count against a container's memory limit
/// and are never read again.
#[cfg(target_os = "linux")]
fn uncache(dir: &std::path::Path) {
    for f in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if let Ok(file) = std::fs::File::open(f.path()) {
            use std::os::fd::AsRawFd;
            unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
    }
}

fn fatal(why: &str) -> ! {
    eprintln!("{{\"event\":\"fatal\",\"error\":{}}}", js(why, true));
    std::process::exit(1)
}

fn cut(p: &Img, [x0, y0, x1, y1]: [u32; 4]) -> Img {
    let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
    let mut out = Img::new(x1 - x0, y1 - y0, p.c);
    for y in y0..y1 {
        out.d[(y - y0) * out.w * p.c..][..out.w * p.c].copy_from_slice(&p.d[(y * p.w + x0) * p.c..][..out.w * p.c]);
    }
    out
}

impl Backend for Server {
    type Page = Img;

    /// Pillow-exact decode (decode.rs), long side capped with INTER_AREA as it is read, then turned.
    fn decode(&self, body: &[u8], ctype: &str, quarter: i32) -> Result<Img, OcrError> {
        let img = decode::decode_fit(body, ctype, self.max_pixels, self.max_side, self.max_decode)
            .map_err(|(s, c)| OcrError::new(s, c))?;
        Ok(cvimg::turn(img, quarter))
    }

    fn dims(&self, p: &Img) -> (usize, usize) {
        (p.w, p.h)
    }

    fn read(&self, p: &Img, red: bool, orient: bool, until: Instant) -> Result<(Vec<Line>, Option<u16>), OcrError> {
        let read = self.ocr().read_bgr(p, red, orient, until).map_err(|_| INTERNAL);
        trim();
        let (lines, turn) = read?.ok_or(OcrError::new(400, "page_too_slow"))?;
        Ok((lines.into_iter().map(|l| Line { text: l.text, bx: l.bbox, score: l.score }).collect(), turn))
    }

    #[cfg(feature = "layout")]
    fn layout(&self) -> bool {
        self.layout.is_some()
    }

    /// The layout models load on the first such page, then stay.
    #[cfg(feature = "layout")]
    fn read_layout(
        &self,
        p: &Img,
        red: bool,
        until: Instant,
    ) -> Result<(Vec<Line>, ocrblaze::layout::Layout), OcrError> {
        let mut ocr = self.ocr();
        // loaded, then out of the file cache before the first page runs: the cache counts against a container's cap
        let r = ocr.load_layout().and_then(|()| {
            #[cfg(target_os = "linux")]
            self.layout.iter().for_each(|d| uncache(d));
            ocr.read_layout_bgr(p, red, Some(until))
        });
        drop(ocr);
        trim();
        let (lines, found) = r.map_err(|_| INTERNAL)?.ok_or(OcrError::new(400, "page_too_slow"))?;
        Ok((lines.into_iter().map(|l| Line { text: l.text, bx: l.bbox, score: l.score }).collect(), found))
    }

    fn line(&self, p: &Img, rect: [u32; 4]) -> Result<(String, f64), OcrError> {
        let r = self.ocr().read_line_bgr(&cut(p, rect)).map_err(|_| INTERNAL);
        trim();
        r
    }

    fn rotated_jpeg(&self, p: &Img) -> Result<Vec<u8>, OcrError> {
        let jpeg = decode::encode_jpeg_q92(p);
        if jpeg.is_empty() {
            return Err(OcrError::new(400, "bad_image"));
        }
        Ok(jpeg)
    }

    /// Redact boxes black, at most CROP_MAX_WIDTH wide (INTER_AREA), PNG.
    fn crop_png(&self, p: &Img, rect: [u32; 4], redact: &[[u32; 4]]) -> Result<Vec<u8>, OcrError> {
        let mut out = cut(p, rect);
        for &[x0, y0, x1, y1] in redact {
            for y in y0 as usize..y1 as usize {
                out.d[(y * out.w + x0 as usize) * out.c..(y * out.w + x1 as usize) * out.c].fill(0);
            }
        }
        if out.w > CROP_MAX_WIDTH {
            let f = CROP_MAX_WIDTH as f64 / out.w as f64;
            out = cvimg::resize_area(&out, CROP_MAX_WIDTH, ((out.h as f64 * f) as usize).max(1));
        }
        let png = decode::encode_png(&out);
        drop(out);
        trim();
        Ok(png)
    }

    /// The page is drawn by a child process (sandbox.rs), already capped to OCRBLAZE_MAX_SIDE; then turned.
    #[cfg(feature = "pdf")]
    fn decode_pdf(&self, body: &[u8], page: usize, quarter: i32) -> Result<(Img, usize), OcrError> {
        let (img, pages) = sandbox::render(body, page, self.max_side, &self.pdf)?;
        trim();
        Ok((cvimg::turn(img, quarter), pages))
    }
}

/// Hands the heap's free memory back to the OS: a page's buffers (tens of MB) are freed in an order malloc's
/// thresholds alone don't return.
fn trim() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0)
    };
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        None => {}
        Some("--help" | "-h") => return println!("{HELP}"),
        Some("--version" | "-V") => return println!("ocrblaze {}", env!("CARGO_PKG_VERSION")),
        Some("--health") => std::process::exit(health()),
        Some("--memory-peak") => match std::fs::read_to_string("/sys/fs/cgroup/memory.peak") {
            Ok(s) => return print!("{}", s.trim()),
            Err(e) => fatal(&format!("cgroup v2 memory.peak: {e}")),
        },
        Some("--rss-peak") => match rss_peak("1") {
            Some(b) => return print!("{b}"),
            None => fatal("no VmHWM in /proc/1/status"),
        },
        Some("--bench") if args.len() > 2 => return bench(&args[2..]),
        #[cfg(feature = "pdf")]
        Some(sandbox::FLAG) => sandbox::child(&args[2..]), // the server's own child: one PDF page, locked down
        Some(a) => {
            eprintln!("unknown argument {a:?}\n\n{HELP}");
            std::process::exit(2)
        }
    }
    if let Err(e) = server::serve(Server::load) {
        fatal(&e.kind().to_string());
    }
}

/// This process's CPU time (user + system), in milliseconds.
fn cpu_ms() -> u64 {
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let ms = |t: libc::timeval| t.tv_sec as u64 * 1000 + t.tv_usec as u64 / 1000;
    ms(u.ru_utime) + ms(u.ru_stime)
}

/// Peak resident memory (VmHWM) of /proc/`pid`, in bytes (Linux).
fn rss_peak(pid: &str) -> Option<u64> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let kb = s.lines().find_map(|l| l.strip_prefix("VmHWM:"))?.trim().trim_end_matches("kB").trim().parse::<u64>();
    kb.ok().map(|k| k << 10)
}

/// GET /health on the configured port: 0 if it answers 200.
fn health() -> i32 {
    use std::io::{Read, Write};
    let port = env_int("OCRBLAZE_PORT", 8868);
    let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", port as u16)) else {
        return 1;
    };
    let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(4)));
    let _ = s.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    let mut head = [0u8; 12];
    match s.read_exact(&mut head) {
        Ok(()) if &head[9..12] == b"200" => 0,
        _ => 1,
    }
}

/// One JSON line per page (a PDF: its first page): its size, how long the decode and the read took, and its lines; the cgroup peak when there is one.
/// OCRBLAZE_BENCH_CHANNEL=red reads each page as /ocr?channel=red does.
fn bench(files: &[String]) {
    let srv = Server::load();
    let red = std::env::var("OCRBLAZE_BENCH_CHANNEL").is_ok_and(|c| c == "red");
    #[cfg(feature = "layout")]
    let layout = std::env::var("OCRBLAZE_BENCH_LAYOUT").is_ok_and(|c| c == "1");
    for f in files {
        let body = std::fs::read(f).unwrap_or_else(|e| fatal(&format!("{f}: {e}")));
        let ext = f.rsplit('.').next().map(str::to_ascii_lowercase);
        let ctype = match ext.as_deref() {
            Some("png") => "image/png",
            Some("webp") => "image/webp",
            _ => "image/jpeg",
        };
        let t = std::time::Instant::now();
        #[cfg(feature = "pdf")]
        let page = if ext.as_deref() == Some("pdf") {
            srv.decode_pdf(&body, 1, 0).map(|p| p.0)
        } else {
            srv.decode(&body, ctype, 0)
        };
        #[cfg(not(feature = "pdf"))]
        let page = srv.decode(&body, ctype, 0);
        let page = page.unwrap_or_else(|e| fatal(&format!("{f}: {}", e.code)));
        let decode_ms = t.elapsed().as_millis();
        let (t, cpu) = (std::time::Instant::now(), cpu_ms());
        let until = Instant::now() + Duration::from_secs(3600);
        #[cfg(feature = "layout")]
        let (lines, found) = if layout {
            let (l, found) = srv.read_layout(&page, red, until).unwrap_or_else(|_| fatal(&format!("{f}: read failed")));
            (l, format!(",\"blocks\":{},\"tables\":{}", found.blocks.len(), found.tables.len()))
        } else {
            (
                srv.read(&page, red, false, until).unwrap_or_else(|_| fatal(&format!("{f}: read failed"))).0,
                String::new(),
            )
        };
        #[cfg(not(feature = "layout"))]
        let (lines, found) =
            (srv.read(&page, red, false, until).unwrap_or_else(|_| fatal(&format!("{f}: read failed"))).0, "");
        let (ms, cpu) = (t.elapsed().as_millis(), cpu_ms() - cpu);
        let texts: Vec<String> = lines.iter().map(|l| js(&l.text, false)).collect();
        let boxes: Vec<String> = lines.iter().map(|l| format!("{:?}", l.bx)).collect();
        let peak =
            std::fs::read_to_string("/sys/fs/cgroup/memory.peak").ok().and_then(|s| s.trim().parse::<u64>().ok());
        println!(
            "{{\"page\":{},\"w\":{},\"h\":{},\"decode_ms\":{decode_ms},\"ms\":{ms},\"cpu_ms\":{cpu},\"peak_mib\":{},\"hwm_mib\":{}{found},\"texts\":[{}],\"boxes\":[{}],\"scores\":{:?}}}",
            js(f.rsplit('/').next().unwrap_or(f), false),
            page.w,
            page.h,
            peak.map_or("null".into(), |p| (p >> 20).to_string()),
            rss_peak("self").map_or("null".into(), |p| (p >> 20).to_string()),
            texts.join(","),
            boxes.join(","),
            lines.iter().map(|l| l.score).collect::<Vec<_>>()
        );
    }
}
