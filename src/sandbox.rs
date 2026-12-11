//! A PDF page is drawn in a child process: `ocrblaze --pdf-page`, this same binary, with no environment. Before it
//! reads a byte of the PDF the child caps its own memory, CPU time, files and processes (setrlimit) and, on Linux,
//! leaves itself only read, write, memory and exit (a seccomp filter: no open, no socket, no exec). A PDF that
//! loops, explodes in memory, crashes or finds a bug in the renderer ends that child, and that one page is refused;
//! the server and every other page carry on. The parent also kills the child at OCRBLAZE_PDF_TIMEOUT_S.
//!
//! Pipe protocol: stdin is the PDF; stdout is pages, width, height (u32 little-endian each) then width*height*3
//! bytes BGR. Exit codes below.
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use ocrblaze::{pdf, server::env_int, server::js, server::OcrError, Img};

pub const FLAG: &str = "--pdf-page";
const HEADER: usize = 12;
const EXIT_INVALID: i32 = 10;
const EXIT_ENCRYPTED: i32 = 11;
const EXIT_NO_PAGE: i32 = 12;
const EXIT_EMPTY: i32 = 13;
const EXIT_TOO_MANY_PAGES: i32 = 14;
const EXIT_SANDBOX: i32 = 3;
const EXIT_ARGS: i32 = 2;

pub struct Limits {
    timeout: Duration,
    memory_mb: u64,
    max_pages: usize,
}

impl Limits {
    pub fn from_env() -> Limits {
        Limits {
            // a scanned page draws in ~40 ms; 5 s is far past any real page
            timeout: Duration::from_secs(env_int("OCRBLAZE_PDF_TIMEOUT_S", 5).clamp(1, 600) as u64),
            memory_mb: env_int("OCRBLAZE_PDF_MEMORY_MB", 512).clamp(64, 4096) as u64,
            max_pages: env_int("OCRBLAZE_PDF_MAX_PAGES", 500).clamp(1, 100_000) as usize,
        }
    }
}

fn refuse(code: &'static str) -> OcrError {
    OcrError::new(400, code)
}

/// The parent's half: run the child on `body`, wait at most `timeout`, check what it sends back.
pub fn render(body: &[u8], page: usize, max_side: usize, l: &Limits) -> Result<(Img, usize), OcrError> {
    let internal = OcrError::new(500, "internal");
    let exe = std::env::current_exe().map_err(|_| internal)?;
    let args = [page, max_side, l.memory_mb as usize, l.timeout.as_secs() as usize, body.len(), l.max_pages]
        .map(|v| v.to_string());
    let mut child = Command::new(exe)
        .arg(FLAG)
        .args(args)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| internal)?;
    let until = Instant::now() + l.timeout;
    let mut out = child.stdout.take().ok_or(internal)?;
    let cap = (HEADER + max_side * max_side * 3) as u64;
    let reader = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = (&mut out).take(cap + 1).read_to_end(&mut v);
        v
    });
    // the child reads all of stdin before it writes: a failed write means it has already gone (its exit says why)
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(body);
    }
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break Some(s),
            Ok(None) if Instant::now() < until => std::thread::sleep(Duration::from_millis(5)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let data = reader.join().unwrap_or_default();
    let Some(status) = status else {
        note("timeout", None);
        return Err(refuse("pdf_too_slow"));
    };
    match status.code() {
        Some(0) => {}
        Some(EXIT_INVALID) => return Err(refuse("bad_pdf")),
        Some(EXIT_ENCRYPTED) => return Err(refuse("encrypted_pdf")),
        Some(EXIT_NO_PAGE) => return Err(refuse("bad_page")),
        Some(EXIT_EMPTY) => return Err(refuse("empty_page")),
        Some(EXIT_TOO_MANY_PAGES) => return Err(refuse("too_many_pages")),
        Some(c @ (EXIT_SANDBOX | EXIT_ARGS)) => {
            note("sandbox", Some(c));
            return Err(internal);
        }
        c => {
            // out of memory, out of CPU time, a forbidden syscall, a crash: this PDF, not the server
            #[cfg(unix)]
            let c = c.or_else(|| std::os::unix::process::ExitStatusExt::signal(&status).map(|s| -s));
            note("failed", c);
            return Err(refuse("unreadable_pdf"));
        }
    }
    let u = |i: usize| data.get(i * 4..i * 4 + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    let (Some(pages), Some(w), Some(h)) = (u(0), u(1), u(2)) else { return Err(internal) };
    let ok = (1..=max_side).contains(&w) && (1..=max_side).contains(&h) && page <= pages;
    if !ok || data.len() != HEADER + w * h * 3 {
        note("bad_output", None);
        return Err(internal);
    }
    let mut d = data;
    d.drain(..HEADER);
    Ok((Img { w, h, c: 3, d }, pages))
}

/// One log line, never the PDF's content.
fn note(what: &str, code: Option<i32>) {
    let code = code.map_or("null".into(), |c| c.to_string());
    eprintln!("{{\"event\":\"pdf_child\",\"result\":{},\"exit\":{code}}}", js(what, true));
}

/// The child's half. Arguments: page, max side, memory MB, CPU seconds, body length, most pages.
pub fn child(args: &[String]) -> ! {
    let n =
        |i: usize| args.get(i).and_then(|a| a.parse::<usize>().ok()).unwrap_or_else(|| std::process::exit(EXIT_ARGS));
    let (page, max_side, memory_mb, cpu_s, len, max_pages) = (n(0), n(1), n(2), n(3), n(4), n(5));
    if lock_down(memory_mb as u64, cpu_s as u64).is_err() {
        std::process::exit(EXIT_SANDBOX); // fail closed: never parse a PDF without the limits
    }
    let mut body = Vec::with_capacity(len);
    if std::io::stdin().lock().take(len as u64).read_to_end(&mut body).is_err() || body.len() != len {
        std::process::exit(EXIT_ARGS);
    }
    let code = match pdf::render_page(body, page, max_side, max_pages) {
        Ok((img, pages)) => {
            let mut out = std::io::stdout().lock();
            let head = [pages as u32, img.w as u32, img.h as u32];
            let ok = head.iter().all(|v| out.write_all(&v.to_le_bytes()).is_ok())
                && out.write_all(&img.d).is_ok()
                && out.flush().is_ok();
            if ok {
                0
            } else {
                EXIT_ARGS
            }
        }
        Err(pdf::PdfError::Invalid) => EXIT_INVALID,
        Err(pdf::PdfError::Encrypted) => EXIT_ENCRYPTED,
        Err(pdf::PdfError::NoSuchPage) => EXIT_NO_PAGE,
        Err(pdf::PdfError::Empty) => EXIT_EMPTY,
        Err(pdf::PdfError::TooManyPages) => EXIT_TOO_MANY_PAGES,
    };
    std::process::exit(code)
}

fn limit(what: libc::c_int, soft: u64, hard: u64) -> Result<(), ()> {
    let r = libc::rlimit { rlim_cur: soft as libc::rlim_t, rlim_max: hard as libc::rlim_t };
    // SAFETY: setrlimit reads one valid rlimit struct
    match unsafe { libc::setrlimit(what as _, &r) } {
        0 => Ok(()),
        _ => Err(()),
    }
}

fn lock_down(memory_mb: u64, cpu_s: u64) -> Result<(), ()> {
    limit(libc::RLIMIT_AS as _, memory_mb << 20, memory_mb << 20)?;
    limit(libc::RLIMIT_CPU as _, cpu_s, cpu_s + 1)?; // SIGXCPU, then SIGKILL
    limit(libc::RLIMIT_FSIZE as _, 0, 0)?; // writes no file
    limit(libc::RLIMIT_CORE as _, 0, 0)?; // leaves no core dump with the page in it
    limit(libc::RLIMIT_NOFILE as _, 4, 4)?; // stdin, stdout, stderr; opens nothing
    limit(libc::RLIMIT_NPROC as _, 0, 0)?; // starts no process or thread
    #[cfg(target_os = "linux")]
    linux::lock_down()?;
    Ok(())
}

#[cfg(target_os = "linux")]
mod linux {
    use libc::{c_long, sock_filter, sock_fprog};

    #[cfg(target_arch = "x86_64")]
    const ARCH: u32 = 0xC000_003E; // AUDIT_ARCH_X86_64
    #[cfg(target_arch = "aarch64")]
    const ARCH: u32 = 0xC000_00B7; // AUDIT_ARCH_AARCH64

    /// Everything a page needs after this point: read the PDF, write the pixels, memory, exit; and what Rust's
    /// panic and abort paths use, so a crash still ends as a crash. Anything else kills the process.
    const ALLOW: [c_long; 21] = [
        libc::SYS_read,
        libc::SYS_write,
        libc::SYS_close,
        libc::SYS_mmap,
        libc::SYS_munmap,
        libc::SYS_mremap,
        libc::SYS_mprotect,
        libc::SYS_madvise,
        libc::SYS_brk,
        libc::SYS_futex,
        libc::SYS_sched_yield,
        libc::SYS_getrandom,
        libc::SYS_clock_gettime,
        libc::SYS_rt_sigreturn,
        libc::SYS_rt_sigprocmask,
        libc::SYS_sigaltstack,
        libc::SYS_getpid,
        libc::SYS_gettid,
        libc::SYS_tgkill,
        libc::SYS_exit,
        libc::SYS_exit_group,
    ];

    fn stmt(code: u32, k: u32) -> sock_filter {
        sock_filter { code: code as u16, jt: 0, jf: 0, k }
    }
    fn jeq(k: u32, jt: u8, jf: u8) -> sock_filter {
        sock_filter { code: (libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K) as u16, jt, jf, k }
    }

    pub fn lock_down() -> Result<(), ()> {
        let (ld, ret) = (libc::BPF_LD | libc::BPF_W | libc::BPF_ABS, libc::BPF_RET | libc::BPF_K);
        let kill = libc::SECCOMP_RET_KILL_PROCESS;
        // seccomp_data: nr at offset 0, arch at 4
        let mut f = vec![stmt(ld, 4), jeq(ARCH, 1, 0), stmt(ret, kill), stmt(ld, 0)];
        for nr in ALLOW {
            f.push(jeq(nr as u32, 0, 1));
            f.push(stmt(ret, libc::SECCOMP_RET_ALLOW));
        }
        f.push(stmt(ret, kill));
        let prog = sock_fprog { len: f.len() as u16, filter: f.as_mut_ptr() };
        // SAFETY: prctl with integer arguments, then with a pointer to a filter that outlives the call
        let ok = unsafe {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0) == 0
                && libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) == 0
                && libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0
                && libc::prctl(libc::PR_SET_SECCOMP, libc::SECCOMP_MODE_FILTER, &prog as *const sock_fprog) == 0
        };
        if ok {
            Ok(())
        } else {
            Err(())
        }
    }
}
