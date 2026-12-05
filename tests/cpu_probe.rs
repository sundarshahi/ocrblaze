// parity/run.sh cpu: the reference forced into each numpy/OpenBLAS kernel this CPU can run (parity/cpu/data/*.json).
// For each: np.linalg.norm of float32 2-vectors must match the formula ocrblaze uses for that OpenBLAS kernel, and
// np.argsort the sort numpy's dispatch picks for the CPU features it reports.
use ocrblaze::{py, xss};
use serde_json::Value;

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

// OpenBLAS kernels whose sdot uses SVE: they add two rounded products, like every x86_64 kernel; the other arm64
// kernels accumulate with FMA (src/cvimg.rs norm32).
const SVE_KERNELS: [&str; 5] = ["armv8sve", "a64fx", "neoversev1", "neoversev2", "neoversen2"];

#[test]
fn every_forced_kernel() {
    let dir = format!("{}/parity/cpu/data", env!("CARGO_MANIFEST_DIR"));
    let Ok(rd) = std::fs::read_dir(&dir) else {
        eprintln!("SKIP: {dir} missing, run parity/run.sh cpu");
        return;
    };
    let mut files: Vec<_> =
        rd.map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    files.sort();
    let mut bad_total = 0;
    for p in files {
        let j: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        let core = j["corename"].as_str().unwrap();
        let feats: Vec<&str> = j["features"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
        let fma = j["machine"] == "aarch64" && !SVE_KERNELS.contains(&core);
        let norm = j["norm"].as_array().unwrap();
        let nbad = norm
            .iter()
            .filter(|r| {
                let (x, y) = (f(&r[0]) as f32, f(&r[1]) as f32);
                let s = if fma { y.mul_add(y, x * x) } else { x * x + y * y };
                s.sqrt() as f64 != f(&r[2])
            })
            .count();
        let lanes = if feats.contains(&"AVX512_SKX") {
            8
        } else if feats.contains(&"AVX2") {
            4
        } else {
            0
        };
        let a = j["argsort"].as_array().unwrap();
        let abad = a
            .iter()
            .filter(|r| {
                let v: Vec<f64> = r[0].as_array().unwrap().iter().map(f).collect();
                let w: Vec<usize> = r[1].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                (if lanes == 0 { py::introsort(&v) } else { xss::argsort(&v, lanes) }) != w
            })
            .count();
        println!(
            "PROBE {:<36} kernel {core:<13} norm ({}): {}/{} exact | argsort ({}): {}/{} exact",
            j["label"].as_str().unwrap(),
            if fma { "fma" } else { "plain" },
            norm.len() - nbad,
            norm.len(),
            ["introsort", "", "", "", "x86-simd-sort avx2", "", "", "", "x86-simd-sort avx512"][lanes],
            a.len() - abad,
            a.len()
        );
        bad_total += nbad + abad;
    }
    assert_eq!(bad_total, 0, "some kernel differs");
}
