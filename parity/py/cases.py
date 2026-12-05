"""Python/numpy answers for src/py.rs's tests, written inside the Python service's image (parity/run.sh py)."""
import json, random, sys, numpy as np

rnd = random.Random(7)
f32 = lambda x: float(np.float32(x))
out = {"round": [], "np_round": [], "mean": [], "argsort": []}
# per-character confidences (float32 softmax maxima), means, box coordinates, plus exact ties like 1/64
xs = [f32(rnd.random()) for _ in range(20000)] + [rnd.random() for _ in range(5000)] + \
     [k / 64 for k in range(65)] + [k / 2 ** 12 for k in range(4097)] + [rnd.randint(0, 4000) + rnd.choice([0, .05, .25, .5, .75]) for _ in range(3000)]
for x in xs:
    for nd in (1, 4, 5):
        out["round"].append([x, nd, round(x, nd)])
    out["np_round"].append([x, float(np.round(np.float64(x), 5))])
for _ in range(4000):
    n = rnd.choice([1, 2, 3, 7, 8, 9, 15, 16, 17, 64, 127, 128, 129, 200, 257, 400]) if rnd.random() < .5 else rnd.randint(1, 300)
    conf = [round(f32(rnd.uniform(.3, 1)), 5) for _ in range(n)]
    out["mean"].append([conf, float(np.mean(conf))])
for _ in range(6000):
    n = rnd.randint(1, 120) if rnd.random() < .8 else rnd.randint(120, 1000)
    pool = [rnd.uniform(.5, 40) for _ in range(rnd.randint(1, 6))]  # few distinct ratios: many ties
    v = [rnd.choice(pool) if rnd.random() < .6 else rnd.uniform(.5, 40) for _ in range(n)]
    if rnd.random() < .1:
        v.sort()  # sorted and reversed inputs stress the pivot choice
        if rnd.random() < .5:
            v.reverse()
    out["argsort"].append([v, np.argsort(np.array(v)).tolist()])
out["isspace"] = [c for c in range(0x110000) if chr(c).isspace()]
json.dump(out, open(sys.argv[1], "w"))
print({k: len(v) for k, v in out.items()})
