"""Round 2: annealed swapping, narrow neck, positive control. Resumes if stopped.
`python run2.py tune` calibrates the starting temperature on seeds 100 and 101."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import skull as sk

LAM, ITERS, HOT = 0.06, 3000, 0.3

def midline(pos, lab):
    """How well the container's middle alone sorts the two groups (0.5 = chance)."""
    right = pos[:, 0] > 0
    return 0.5 + 0.5 * abs(right[lab].mean() - right[~lab].mean())

def job(a):
    shape, seed, kind, hot = a
    t = time.time()
    f = f"results/round2/{shape}_{seed}_{kind}" + ("" if seed < 100 else f"_{hot}")
    if not os.path.exists(f + ".json"):
        net, pos, test = sk.train(shape, seed, LAM, iters=ITERS, hot=hot, one_digit=kind == "one", sealed=kind == "sealed")
        m, s, al = sk.measure(net, pos, test, seed)
        m["mid"] = midline(pos[al], s[al] > 0)
        m["wiring"] = (np.abs(net.p["W"]) * sk.distances(pos)).sum()
        np.savez_compressed(f + ".npz", pos=pos, s=s, alive=al, W=net.p["W"])
        json.dump({"shape": shape, "seed": seed, "kind": kind, "hot": hot,
                   **{k: float(v) for k, v in m.items()}}, open(f + ".json", "w"))
    return a, json.load(open(f + ".json")), time.time() - t

if __name__ == "__main__":
    tune = sys.argv[1:] == ["tune"]
    if tune:
        jobs = [("narrow", k, one, h) for h in (0.3, 1.0)
                for one, seeds in (("both", (100, 101)), ("one", (100, 101)), ("sealed", (100, 101, 102, 103)))
                for k in seeds]
    else:
        jobs = [(s, k, one, HOT) for k in range(20, 32)
                for s, one in (("narrow", "both"), ("strip", "both"), ("narrow", "sealed"))]
    with ProcessPoolExecutor(8) as ex:
        for a, m, t in ex.map(job, jobs):
            show = ["accA", "accB", "alive", "cut", "neigh", "mean_len", "wiring"] + (["mid"] if a[2] == "sealed" else [])
            print(a, *(f"{k}={m[k]:.2f}" for k in show) if tune else (), f"{t:.0f}s", flush=True)
