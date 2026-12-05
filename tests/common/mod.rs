#![allow(dead_code)]
//! Reader for the records parity/binio.py writes.
pub struct R {
    b: Vec<u8>,
    p: usize,
}

impl R {
    pub fn open(name: &str) -> Option<R> {
        let path = format!("{}/parity/cvgeom/data/{}", env!("CARGO_MANIFEST_DIR"), name);
        match std::fs::read(&path) {
            Ok(b) => Some(R { b, p: 0 }),
            Err(_) => {
                eprintln!("SKIP: {path} missing; run parity/run.sh");
                None
            }
        }
    }
    pub fn done(&self) -> bool {
        self.p >= self.b.len()
    }
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let a = self.b[self.p..self.p + N].try_into().unwrap();
        self.p += N;
        a
    }
    pub fn u32(&mut self) -> usize {
        u32::from_le_bytes(self.take()) as usize
    }
    pub fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take())
    }
    pub fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.take())
    }
    pub fn f32s(&mut self) -> Vec<f32> {
        (0..self.u32()).map(|_| f32::from_le_bytes(self.take())).collect()
    }
    pub fn i32s(&mut self) -> Vec<i32> {
        (0..self.u32()).map(|_| i32::from_le_bytes(self.take())).collect()
    }
    pub fn i64s(&mut self) -> Vec<i64> {
        (0..self.u32()).map(|_| i64::from_le_bytes(self.take())).collect()
    }
    pub fn u8s(&mut self) -> Vec<u8> {
        let n = self.u32();
        self.p += n;
        self.b[self.p - n..self.p].to_vec()
    }
}
