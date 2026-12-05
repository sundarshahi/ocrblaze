"""What the Python reference computes on this CPU under each kernel numpy and OpenBLAS can be forced into
(parity/run.sh cpu). Run once per setting of OPENBLAS_CORETYPE / NPY_DISABLE_CPU_FEATURES; writes one JSON file:
the kernel actually chosen, np.linalg.norm of float32 2-vectors (RapidOCR's crop size), np.argsort (its
recogniser order)."""
import ctypes, glob, json, os, random, sys
import numpy as np

label, out = sys.argv[1], sys.argv[2]


def corename():
    for lib in glob.glob(os.path.join(os.path.dirname(np.__file__), "..", "numpy.libs", "*openblas*")):
        so = ctypes.CDLL(lib)
        for fn in ("scipy_openblas_get_corename64_", "openblas_get_corename64_", "openblas_get_corename"):
            if hasattr(so, fn):
                f = getattr(so, fn)
                f.restype = ctypes.c_char_p
                return f().decode()
    return "?"


from numpy._core._multiarray_umath import __cpu_features__ as feats

rnd = random.Random(11)
f32 = np.float32
norm = []
for i in range(60000):
    if i % 3 == 0:  # ordinary box sides
        d = [f32(rnd.uniform(-900, 900)), f32(rnd.uniform(-60, 60))]
    else:  # sides within a few float32 steps of a whole length: where the kernels' roundings show
        n, t = rnd.randint(1, 2000), rnd.uniform(0, 6.2832)
        d = [f32(n * np.cos(t)), f32(n * np.sin(t))]
        if i % 3 == 2:
            d[1] = np.nextafter(d[1], f32(np.inf) if rnd.random() < .5 else f32(-np.inf))
    a = np.array(d, dtype=np.float32)
    norm.append([float(a[0]), float(a[1]), float(np.linalg.norm(a))])

arg = []
for _ in range(3000):
    n = rnd.randint(2, 300) if rnd.random() < .85 else rnd.randint(300, 1200)
    pool = [rnd.uniform(.5, 40) for _ in range(rnd.randint(1, 6))]
    v = [rnd.choice(pool) if rnd.random() < .6 else rnd.uniform(.5, 40) for _ in range(n)]
    arg.append([v, np.argsort(np.array(v)).tolist()])

json.dump({"label": label, "corename": corename(), "machine": os.uname().machine,
           "features": sorted(k for k, v in feats.items() if v), "norm": norm, "argsort": arg}, open(out, "w"))
print(label, corename(), "features:", " ".join(sorted(k for k, v in feats.items() if v)))
