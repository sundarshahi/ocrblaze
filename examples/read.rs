//! Read the text on one page with the library alone.
//!
//!   cargo run --release --example read -- MODELS_DIR page.ppm
//!
//! The page is a binary PPM (P6, 8-bit RGB) so the example needs no image crate: `magick page.png page.ppm` or any
//! decoder that gives RGB8 pixels works the same way with `Image::new`.
use ocrblaze::{Config, Image, Ocr};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, models, page] = &args[..] else {
        return Err("usage: read MODELS_DIR page.ppm".into());
    };
    let mut ocr = Ocr::new(Config::new(models))?;
    for line in ocr.read(&ppm(&std::fs::read(page)?)?)? {
        println!("{:.4}  {}  {:?}", line.score, line.text, line.bbox);
    }
    Ok(())
}

/// A binary PPM: "P6", width, height, 255, one whitespace byte, then the pixels. Comments are not supported.
fn ppm(b: &[u8]) -> Result<Image, Box<dyn std::error::Error>> {
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while i < b.len() && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        if start == i {
            return Err("not a P6 PPM".into());
        }
        fields.push(std::str::from_utf8(&b[start..i])?.to_string());
    }
    if fields[0] != "P6" || fields[3] != "255" {
        return Err("not an 8-bit P6 PPM".into());
    }
    let (w, h): (usize, usize) = (fields[1].parse()?, fields[2].parse()?);
    let data = b.get(i + 1..).ok_or("truncated PPM")?.to_vec();
    Ok(Image::new(w, h, data).ok_or("PPM pixel data does not match its size")?)
}
