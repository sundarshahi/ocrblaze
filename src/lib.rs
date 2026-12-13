//! PaddleOCR (PP-OCRv5) in Rust: text detection and recognition on ONNX Runtime, giving the same lines, boxes and
//! scores as RapidOCR 3.10 in Python with the same models, in less memory.
//!
//! ```no_run
//! use ocrblaze::{Config, Image, Ocr};
//!
//! let mut ocr = Ocr::new(Config::new("models"))?;
//! let page = Image::new(640, 480, vec![255; 640 * 480 * 3]).unwrap(); // RGB8, row by row
//! for line in ocr.read(&page)? {
//!     println!("{} {:.4} {:?}", line.text, line.score, line.bbox);
//! }
//! # Ok::<(), ocrblaze::Error>(())
//! ```
//!
//! The models directory holds the detector cut into pieces (`det_s1.onnx` ... `det_tc.onnx`, made by
//! `build/split_det.py` from PP-OCRv5_mobile_det) and a PP-OCRv5 recogniser with its character list
//! (`<name>.onnx`, `<name>.keys.txt`). See the README for how to get them.
//!
//! Modules marked hidden in the docs (`cvgeom`, `cvimg`, `decode`, `py`, `server`, `engine`, `tiled`) are public only
//! for the parity tests and the server binary: they are not part of the API and may change in any release.
use std::{fmt, path::PathBuf};

// Ports kept line for line with the code they reproduce (and re-synced from it); clippy's rewrites would move them away.
#[allow(
    clippy::precedence,
    clippy::nonminimal_bool,
    clippy::double_comparisons,
    clippy::if_same_then_else,
    clippy::manual_clamp,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]
#[doc(hidden)]
pub mod cvgeom;
#[allow(
    clippy::precedence,
    clippy::nonminimal_bool,
    clippy::double_comparisons,
    clippy::if_same_then_else,
    clippy::manual_clamp,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]
#[doc(hidden)]
pub mod cvimg;
#[cfg(feature = "decode")]
#[allow(
    clippy::precedence,
    clippy::nonminimal_bool,
    clippy::double_comparisons,
    clippy::if_same_then_else,
    clippy::manual_clamp,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]
#[doc(hidden)]
pub mod decode;
#[allow(
    clippy::precedence,
    clippy::nonminimal_bool,
    clippy::double_comparisons,
    clippy::if_same_then_else,
    clippy::manual_clamp,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]
#[doc(hidden)]
pub mod engine;
#[cfg(feature = "layout")]
pub mod layout;
#[allow(
    clippy::precedence,
    clippy::nonminimal_bool,
    clippy::double_comparisons,
    clippy::if_same_then_else,
    clippy::manual_clamp,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]
#[cfg(feature = "pdf")]
#[doc(hidden)]
pub mod pdf;
#[doc(hidden)]
pub mod py;
#[cfg(feature = "server")]
#[doc(hidden)]
pub mod server;
#[allow(
    clippy::precedence,
    clippy::nonminimal_bool,
    clippy::double_comparisons,
    clippy::if_same_then_else,
    clippy::manual_clamp,
    clippy::needless_range_loop,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]
#[doc(hidden)]
pub mod tiled;
// a C++ port: x86 MINPD/MAXPD semantics need `!(a < b)` as written
#[allow(clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
#[doc(hidden)]
pub mod xss;

#[doc(hidden)]
pub use cvimg::Img;
pub use engine::Line;
use ort::session::{builder::GraphOptimizationLevel, Session};

/// The recogniser every parity result was measured with.
pub const DEFAULT_RECOGNIZER: &str = "devanagari_PP-OCRv5_mobile_rec";

/// Where the models are and how to run them.
#[derive(Clone, Debug)]
pub struct Config {
    /// Directory with the detector pieces and the recogniser.
    pub models_dir: PathBuf,
    /// Recogniser file stem: `<models_dir>/<recognizer>.onnx` and `.keys.txt`.
    pub recognizer: String,
    /// ONNX Runtime threads inside one operator, in one pool all the models share.
    pub threads: usize,
    /// Detector tile side in pixels (a multiple of 32). Smaller tiles use less memory; the result is the same.
    /// 384 is about 14 MiB under 512 for about 5% more time. 0 runs the whole detector
    /// (`PP-OCRv5_mobile_det.onnx`) in one go: about 250 MiB more at a 2000 px page. The default is 384 on arm64
    /// and 0 on x86_64, where only the whole model gives RapidOCR's exact map (tiles move its last digits).
    pub tile: usize,
    /// 0 = the detector sees the page at full resolution (RapidOCR `limit_type: min`, 64); else the long side is
    /// capped at this many pixels (`limit_type: max`), which is faster but can lose small text.
    pub det_max_side: usize,
    /// Directory with `layout.onnx` (Docling Heron) and `table.onnx` (SLANet_plus), for [`Ocr::read_layout`]. They
    /// are loaded on its first call, then kept.
    #[cfg(feature = "layout")]
    pub layout_dir: Option<PathBuf>,
    /// The most tables [`Ocr::read_layout`] reads on one page (the best scored first).
    #[cfg(feature = "layout")]
    pub max_tables: usize,
}

impl Config {
    pub fn new(models_dir: impl Into<PathBuf>) -> Config {
        Config {
            models_dir: models_dir.into(),
            recognizer: DEFAULT_RECOGNIZER.into(),
            threads: 2,
            tile: if cfg!(target_arch = "x86_64") { 0 } else { 384 },
            det_max_side: 0,
            #[cfg(feature = "layout")]
            layout_dir: None,
            #[cfg(feature = "layout")]
            max_tables: 8,
        }
    }
}

/// An 8-bit RGB image, row by row, no padding.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Image {
    /// None unless `data` holds exactly `width * height * 3` bytes.
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Option<Image> {
        (width.checked_mul(height).and_then(|n| n.checked_mul(3)) == Some(data.len())).then_some(Image {
            width,
            height,
            data,
        })
    }

    fn to_bgr(&self) -> Img {
        let mut d = self.data.clone();
        d.chunks_exact_mut(3).for_each(|p| p.swap(0, 2));
        Img { w: self.width, h: self.height, c: 3, d }
    }
}

#[derive(Debug)]
pub enum Error {
    /// ONNX Runtime failed to load or run a model.
    Runtime(ort::Error),
    /// A model or character list could not be read.
    Io(std::io::Error),
    /// The image's data length is not width * height * 3, or a side is 0.
    BadImage,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Runtime(e) => write!(f, "onnx runtime: {e}"),
            Error::Io(e) => write!(f, "models: {e}"),
            Error::BadImage => f.write_str("image data is not width * height * 3 bytes"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Runtime(e) => Some(e),
            Error::Io(e) => Some(e),
            Error::BadImage => None,
        }
    }
}

impl From<ort::Error> for Error {
    fn from(e: ort::Error) -> Error {
        Error::Runtime(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e)
    }
}

/// The models, loaded once. Reads one page at a time (`&mut self`); for parallel pages make one `Ocr` per thread.
pub struct Ocr {
    engine: engine::Engine,
    #[cfg(feature = "layout")]
    layout: Option<layout::Models>,
    #[cfg(feature = "layout")]
    env: ort::environment::Environment,
    #[cfg(feature = "layout")]
    config: Config,
}

/// RapidOCR's session options plus the memory settings: all graph optimisations, CPU arena off, memory pattern off.
/// Threads come from the environment's one pool (`threads` inside an operator, one operator at a time).
fn session(env: &ort::environment::Environment, path: &std::path::Path) -> ort::Result<Session> {
    Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::All)?
        .with_memory_pattern(false)?
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])?
        .commit_from_file(path)
}

impl Ocr {
    pub fn new(config: Config) -> Result<Ocr, Error> {
        // one pool for all the sessions (12) instead of one per session
        let pool = ort::environment::GlobalThreadPoolOptions::default()
            .with_intra_threads(config.threads.max(1))
            .and_then(|p| p.with_inter_threads(1))?;
        let env = ort::init().with_telemetry(false).with_global_thread_pool(pool).build()?;
        let dir = &config.models_dir.clone();
        let open = |f: &str| session(&env, &dir.join(f));
        let keys = std::fs::read_to_string(dir.join(format!("{}.keys.txt", config.recognizer)))?;
        // CTCLabelDecode: "blank", the keys file's lines (\r and \n stripped), then " "
        let mut chars = vec!["blank".to_string()];
        chars.extend(keys.lines().map(|l| l.trim_matches(['\r', '\n']).to_string()));
        chars.push(" ".into());
        let mut engine = engine::Engine {
            det: tiled::Tiled::load(open, config.tile)?,
            rec: open(&format!("{}.onnx", config.recognizer))?,
            chars,
            det_max_side: config.det_max_side,
        };
        // warm-up, so both models are ready before the first page
        let mut warm = Img::new(256, 64, 3);
        warm.d.fill(255);
        warm.d[(20 * 256 + 40) * 3..(44 * 256 + 40) * 3].fill(0);
        engine.read(&warm, false)?;
        engine.line(&warm)?;
        Ok(Ocr {
            engine,
            #[cfg(feature = "layout")]
            layout: None,
            #[cfg(feature = "layout")]
            env,
            #[cfg(feature = "layout")]
            config,
        })
    }

    /// Every text line on the page: its text, its box in the page's pixels (four corners, clockwise from top left,
    /// rounded to 0.1 px) and its mean character confidence (rounded to 0.0001). Lines that are only whitespace are
    /// dropped.
    pub fn read(&mut self, page: &Image) -> Result<Vec<Line>, Error> {
        Ok(self.engine.read(&checked(page)?.to_bgr(), false)?)
    }

    /// [`Ocr::read`] after putting the page upright: (the lines of the upright page, Some(the clockwise turn, 0, 90,
    /// 180 or 270, that made it upright) or None when that could not be told and the page was read as it is).
    pub fn read_upright(&mut self, page: &Image) -> Result<(Vec<Line>, Option<u16>), Error> {
        let read = self.engine.read_upright(&checked(page)?.to_bgr(), false, None, true)?;
        Ok(read.unwrap_or_default())
    }

    /// The recogniser alone on an image that holds one line of text: (text, confidence rounded to 0.0001).
    pub fn read_line(&mut self, line: &Image) -> Result<(String, f64), Error> {
        Ok(self.engine.line(&checked(line)?.to_bgr())?)
    }

    /// [`Ocr::read`] on a BGR [`Img`] (the server's decoded pages), without a copy; `red` as `/ocr?channel=red`,
    /// `orient` as [`Ocr::read_upright`]. Given up past `until`: `None`.
    #[doc(hidden)]
    pub fn read_bgr(
        &mut self,
        page: &Img,
        red: bool,
        orient: bool,
        until: std::time::Instant,
    ) -> ort::Result<Option<(Vec<Line>, Option<u16>)>> {
        self.engine.read_upright(page, red, Some(until), orient)
    }

    /// The lines as [`Ocr::read`] gives them, and the page's layout: its blocks (layout regions and the lines in
    /// each) and its tables (cells with their text, HTML, Markdown). The layout models (`Config::layout_dir`) are
    /// loaded on the first call.
    #[cfg(feature = "layout")]
    pub fn read_layout(&mut self, page: &Image) -> Result<(Vec<Line>, layout::Layout), Error> {
        let page = checked(page)?.to_bgr();
        Ok(self.read_layout_bgr(&page, false, None)?.unwrap_or_default())
    }

    /// [`Ocr::read_layout`] on a BGR [`Img`]; given up past `until`: `None`.
    #[cfg(feature = "layout")]
    #[doc(hidden)]
    pub fn read_layout_bgr(
        &mut self,
        page: &Img,
        red: bool,
        until: Option<std::time::Instant>,
    ) -> Result<Option<(Vec<Line>, layout::Layout)>, Error> {
        self.load_layout()?;
        let Some(lines) = self.engine.read_until(page, red, until)? else { return Ok(None) };
        let models = self.layout.as_mut().expect("loaded above");
        Ok(models.read(page, &lines, self.config.max_tables, until)?.map(|l| (lines, l)))
    }

    /// Loads the layout models now, unless they are loaded (else the first [`Ocr::read_layout`] does).
    #[cfg(feature = "layout")]
    pub fn load_layout(&mut self) -> Result<(), Error> {
        if self.layout.is_none() {
            let Some(dir) = &self.config.layout_dir else {
                return Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "no layout models (Config::layout_dir)",
                )));
            };
            self.layout = Some(layout::Models::load(|p| session(&self.env, p), dir)?);
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn read_line_bgr(&mut self, line: &Img) -> ort::Result<(String, f64)> {
        self.engine.line(line)
    }
}

fn checked(img: &Image) -> Result<&Image, Error> {
    let want = img.width.checked_mul(img.height).and_then(|n| n.checked_mul(3));
    if img.width == 0 || img.height == 0 || want != Some(img.data.len()) {
        return Err(Error::BadImage);
    }
    Ok(img)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_checks_its_size() {
        assert!(Image::new(2, 2, vec![0; 12]).is_some());
        assert!(Image::new(2, 2, vec![0; 11]).is_none());
        assert!(Image::new(usize::MAX, 2, vec![]).is_none());
        let bad = Image { width: 0, height: 4, data: vec![] };
        assert!(matches!(checked(&bad), Err(Error::BadImage)));
    }

    #[test]
    fn rgb_becomes_bgr() {
        let img = Image::new(1, 1, vec![1, 2, 3]).unwrap();
        assert_eq!(img.to_bgr().d, vec![3, 2, 1]);
    }

    #[test]
    fn red_only_drops_yellow_and_red_print() {
        // BGR: yellow, red, black, blue, white
        let mut page = Img { w: 5, h: 1, c: 3, d: vec![0, 255, 255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 255, 255, 255] };
        page.red_only();
        assert_eq!(page.d, [255, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 255, 255, 255]);
    }
}
