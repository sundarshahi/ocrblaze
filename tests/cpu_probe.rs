// Report for parity/run.sh cpu: for each kernel the reference was forced into (parity/cpu/data/*.json), which
// float32 formula reproduces its np.linalg.norm of 2-vectors, and whether np.argsort keeps introsort's order.
use ocrblaze::py::argsort;
use serde_json::Value;

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

#[test]
fn cpu_probe_report() {
    let dir = format!("{}/parity/cpu/data", env!("CARGO_MANIFEST_DIR"));
    let Ok(rd) = std::fs::read_dir(&dir) else {
        eprintln!("SKIP: {dir} missing, run parity/run.sh cpu");
        return;
    };
    let mut files: Vec<_> = rd.map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    files.sort();
    let cands: [(&str, fn(f32, f32) -> f32); 5] = [
        ("fma(y,y,x*x)", |x, y| y.mul_add(y, x * x)),
        ("fma(x,x,y*y)", |x, y| x.mul_add(x, y * y)),
        ("x*x+y*y", |x, y| x * x + y * y),
        ("f64 sum", |x, y| ((x as f64) * (x as f64) + (y as f64) * (y as f64)) as f32),
        ("fma(x,x,fma(y,y,0))", |x, y| x.mul_add(x, y.mul_add(y, 0.0))),
    ];
    for p in files {
        let j: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        let norm = j["norm"].as_array().unwrap();
        let mut line = format!("PROBE {} core={} |", j["label"].as_str().unwrap(), j["corename"].as_str().unwrap());
        for (name, c) in cands {
            let bad = norm.iter().filter(|r| (c(f(&r[0]) as f32, f(&r[1]) as f32)).sqrt() as f64 != f(&r[2])).count();
            line += &format!(" {name}: {bad} off |");
        }
        let a = j["argsort"].as_array().unwrap();
        let bad = a
            .iter()
            .filter(|r| {
                let v: Vec<f64> = r[0].as_array().unwrap().iter().map(f).collect();
                let w: Vec<usize> = r[1].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                argsort(&v) != w
            })
            .count();
        line += &format!(" argsort vs introsort: {bad}/{} off", a.len());
        println!("{line}");
        println!("PROBE   features: {}", j["features"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect::<Vec<_>>().join(" "));
    }
}
