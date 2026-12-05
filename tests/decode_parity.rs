//! Compares decode() and the encoders with what parity/gen.py recorded from the Python reference (parity/reference) in its image.
//! PARITY_DIR (default parity/decode/data), OCRBLAZE_IMAGE_LIBS (the wheel's library dir). Writes the Rust encodings to
//! $PARITY_DIR/rs/ so parity/check_rs.py can read them back with cv2.
use ocrblaze::decode::{decode, encode_jpeg_q92, encode_png, Img};
use std::collections::BTreeMap;
use std::fs;

const MAX_PIXELS: u64 = 4_500_000; // the server's OCRBLAZE_MAX_PIXELS default

#[test]
fn parity() {
    let dir = std::env::var("PARITY_DIR").unwrap_or("parity/decode/data".into());
    let manifest = fs::read_to_string(format!("{dir}/manifest.tsv")).expect("run parity/run.sh (gen.py) first");
    let (mut tally, mut bad) = (BTreeMap::<String, (u32, u32)>::new(), vec![]);
    for line in manifest.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (name, ctype) = (f[0], f[1]);
        let body = fs::read(format!("{dir}/corpus/{name}")).unwrap();
        let got = match decode(&body, ctype, MAX_PIXELS) {
            Ok(i) => {
                let exp = format!("{dir}/exp/{name}.bgr");
                let same = f[2] == "ok"
                    && (i.w, i.h) == (f[3].parse().unwrap(), f[4].parse().unwrap())
                    && fs::read(&exp).unwrap() == i.d;
                if same {
                    None
                } else {
                    Some(format!("ok {}x{}", i.w, i.h))
                }
            }
            Err((s, c)) => (f[2] != s.to_string() || f[3] != c).then(|| format!("{s} {c}")),
        };
        let t = tally.entry(name.split('_').next().unwrap().to_string()).or_default();
        t.1 += 1;
        match got {
            None => t.0 += 1,
            Some(g) => bad.push(format!("{name} ({ctype}): python {} / rust {g}", f[2..].join(" "))),
        }
    }
    // encoders
    fs::create_dir_all(format!("{dir}/rs")).unwrap();
    let enc = fs::read_to_string(format!("{dir}/enc.tsv")).unwrap();
    for line in enc.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (w, h) = (f[1].parse().unwrap(), f[2].parse().unwrap());
        let img = Img { w, h, c: 3, d: fs::read(format!("{dir}/enc/{}.bgr", f[0])).unwrap() };
        let (jpg, png) = (encode_jpeg_q92(&img), encode_png(&img));
        fs::write(format!("{dir}/rs/{}.jpg", f[0]), &jpg).unwrap();
        fs::write(format!("{dir}/rs/{}.png", f[0]), &png).unwrap();
        let t = tally.entry("encode_jpeg_bytes".into()).or_default();
        t.1 += 1;
        if jpg == fs::read(format!("{dir}/enc/{}.cv.jpg", f[0])).unwrap() {
            t.0 += 1
        } else {
            bad.push(format!("{}: jpeg bytes differ", f[0]))
        }
        // our own PNG reader where decode() accepts the size; parity/check_rs.py covers every size with cv2
        if w >= 16 && h >= 16 {
            let t = tally.entry("encode_png_pixels".into()).or_default();
            t.1 += 1;
            match decode(&png, "image/png", u64::MAX / 4) {
                Ok(back) if back.d == img.d => t.0 += 1,
                _ => bad.push(format!("{}: png pixels differ", f[0])),
            }
        }
    }
    for (k, (ok, n)) in &tally {
        println!("{k:>18}: {ok}/{n}");
    }
    bad.iter().for_each(|b| println!("MISMATCH {b}"));
    assert!(bad.is_empty(), "{} mismatches", bad.len());
}
