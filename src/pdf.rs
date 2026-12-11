//! One PDF page to pixels with hayro (pure Rust, no unsafe in hayro itself), long side capped like a picture.
//! The server never calls this in its own process: a PDF is hostile input with a far larger surface than JPEG/PNG,
//! so `ocrblaze --pdf-page` runs it in a child under memory, CPU and syscall limits (main.rs).
use crate::Img;
use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::{LoadPdfError, Pdf};
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{render, PixmapSettings, RenderCache, RenderSettings};

/// At most 300 DPI: a small page (a receipt, a card) is not blown up past what a scanner would give.
const MAX_SCALE: f32 = 300.0 / 72.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdfError {
    /// not a PDF hayro can open
    Invalid,
    /// encrypted with a password we don't have
    Encrypted,
    /// `page` is past the last page (pages count from 1)
    NoSuchPage,
    /// the page has no area
    Empty,
    /// more pages than the server reads from one PDF (OCRBLAZE_PDF_MAX_PAGES)
    TooManyPages,
}

/// Page `page` (from 1) of `bytes`, BGR, its long side `max_side` (or smaller at 300 DPI), on white; and the
/// document's page count. A document of more than `max_pages` pages is refused before any page is drawn: a caller
/// that reads every page would otherwise queue hours of work (a 3.6 MB PDF can claim 30,000 pages).
pub fn render_page(bytes: Vec<u8>, page: usize, max_side: usize, max_pages: usize) -> Result<(Img, usize), PdfError> {
    let pdf = Pdf::new(bytes).map_err(|e| match e {
        LoadPdfError::Decryption(_) => PdfError::Encrypted,
        _ => PdfError::Invalid,
    })?;
    let pages = pdf.pages();
    let total = pages.len();
    if total > max_pages {
        return Err(PdfError::TooManyPages);
    }
    let p = page.checked_sub(1).and_then(|i| pages.get(i)).ok_or(PdfError::NoSuchPage)?;
    let (w, h) = p.render_dimensions();
    if !(w.is_finite() && h.is_finite()) || w < 1.0 || h < 1.0 {
        return Err(PdfError::Empty);
    }
    let scale = (max_side as f32 / w.max(h)).min(MAX_SCALE);
    if (w * scale) < 1.0 || (h * scale) < 1.0 {
        return Err(PdfError::Empty);
    }
    // hayro truncates `size * scale` to whole pixels, so 216 pt at 300 dpi
    // (899.99994) would come out 899: aim each axis at the rounded size.
    let fit = |side: f32| ((side * scale).round() + 0.25) / side;
    let pix = render(
        p,
        &RenderCache::new(),
        &InterpreterSettings::default(),
        &RenderSettings::default(),
        &PixmapSettings { x_scale: fit(w), y_scale: fit(h), bg_color: WHITE },
    );
    let (pw, ph) = (pix.width() as usize, pix.height() as usize);
    let mut img = Img::new(pw, ph, 3);
    // opaque white background: premultiplied RGBA is plain RGBA
    for (bgr, rgba) in img.d.chunks_exact_mut(3).zip(pix.data_as_u8_slice().chunks_exact(4)) {
        bgr.copy_from_slice(&[rgba[2], rgba[1], rgba[0]]);
    }
    Ok((img, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-page PDF of `w` x `h` points with a black square at (10, 10)-(40, 40); offsets computed, not typed.
    pub fn tiny_pdf(w: u32, h: u32) -> Vec<u8> {
        pages_pdf(w, h, 1)
    }

    /// `n` pages, each the page of `tiny_pdf`, sharing one content stream.
    pub fn pages_pdf(w: u32, h: u32, n: usize) -> Vec<u8> {
        let stream = "0 0 0 rg 10 10 30 30 re f";
        let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", i + 4)).collect();
        let mut objs = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")),
            format!("<< /Length {} >>\nstream\n{stream}\nendstream", stream.len()),
        ];
        objs.extend((0..n).map(|_| format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Contents 3 0 R >>")));
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offs = Vec::new();
        for (i, o) in objs.iter().enumerate() {
            offs.push(out.len());
            out.extend(format!("{} 0 obj\n{o}\nendobj\n", i + 1).bytes());
        }
        let xref = out.len();
        out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).bytes());
        for o in offs {
            out.extend(format!("{o:010} 00000 n \n").bytes());
        }
        out.extend(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objs.len() + 1).bytes());
        out
    }

    #[test]
    fn renders_capped_bgr_on_white() {
        let (img, pages) = render_page(tiny_pdf(612, 792), 1, 2000, 500).unwrap();
        assert_eq!(pages, 1);
        assert_eq!((img.w, img.h, img.c), (1545, 2000, 3)); // 792 pt -> 2000 px
        assert_eq!(&img.d[..3], &[255, 255, 255]); // top left: white
        let s = 2000.0 / 792.0;
        let (x, y) = ((25.0 * s) as usize, img.h - (25.0 * s) as usize); // PDF y grows upwards
        assert_eq!(&img.d[(y * img.w + x) * 3..][..3], &[0, 0, 0]);
    }

    #[test]
    fn small_page_stops_at_300_dpi() {
        let (img, _) = render_page(tiny_pdf(144, 72), 1, 2000, 500).unwrap();
        assert_eq!((img.w, img.h), (600, 300));
    }

    #[test]
    fn rounds_to_whole_pixels_not_down() {
        // 3 x 4.33 inches at 300 dpi: 216 * 300/72 is 899.99994 in f32
        let (img, _) = render_page(tiny_pdf(216, 312), 1, 4000, 500).unwrap();
        assert_eq!((img.w, img.h), (900, 1300));
    }

    #[test]
    fn refuses_more_pages_than_allowed_before_drawing_any() {
        assert_eq!(render_page(pages_pdf(612, 792, 3), 1, 2000, 2).unwrap_err(), PdfError::TooManyPages);
        assert_eq!(render_page(pages_pdf(612, 792, 3), 3, 2000, 3).unwrap().1, 3);
    }

    #[test]
    fn refusals() {
        assert_eq!(render_page(b"not a pdf".to_vec(), 1, 2000, 500).unwrap_err(), PdfError::Invalid);
        assert_eq!(render_page(tiny_pdf(612, 792), 2, 2000, 500).unwrap_err(), PdfError::NoSuchPage);
        assert_eq!(render_page(tiny_pdf(612, 792), 0, 2000, 500).unwrap_err(), PdfError::NoSuchPage);
    }
}
