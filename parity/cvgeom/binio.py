import struct
import numpy as np


class W:
    """Little-endian record writer read by tests/common/mod.rs."""

    def __init__(self, path):
        self.f = open(path, "wb")

    def u32(self, v): self.f.write(struct.pack("<I", int(v)))
    def i64(self, v): self.f.write(struct.pack("<q", int(v)))
    def f64(self, v): self.f.write(struct.pack("<d", float(v)))
    def f32s(self, a): a = np.ascontiguousarray(a, dtype="<f4"); self.u32(a.size); self.f.write(a.tobytes())
    def i32s(self, a): a = np.ascontiguousarray(a, dtype="<i4"); self.u32(a.size); self.f.write(a.tobytes())
    def i64s(self, a): a = np.ascontiguousarray(a, dtype="<i8"); self.u32(a.size); self.f.write(a.tobytes())
    def u8s(self, a): a = np.ascontiguousarray(a, dtype="u1"); self.u32(a.size); self.f.write(a.tobytes())
    def close(self): self.f.close()
