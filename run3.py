"""Round 3: output units live in the container and their wires cost length.
`python run3.py tune` calibrates the readout cost on seeds 100 to 102."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import skull as sk
from run2 import LAM, ITERS, HOT, midline

READ = 0.06

def job(a):
    shape, seed, kind, read = a
    t = time.time()
    f = f"results/round3/{shape}_{seed}_{kind}_{read}"
    if not os.path.exists(f + ".json"):
        net, pos, test = sk.train(shape, seed, LAM, iters=ITERS, hot=HOT, sealed=kind == "sealed", readout=read)
        n = 300
        m, s, al = sk.measure(net, pos[:n], test, seed)
        right = pos[:, 0] > 0
        h, W, V = right[:n], np.abs(net.p["W"]), np.abs(net.p["V"])
        m["mid"] = midline(pos[:n][al], s[al] > 0)
        m["small"] = min(h[al].mean(), 1 - h[al].mean())  # smaller half's share of neurons
        m["cross"] = W[h[:, None] != h].sum() / W.sum()
        m["crossV"] = V[right[n:, None] != h].sum() / V.sum()
        m["L_a"], m["L_b"] = sk.accuracy(net, test, ~h)
        m["R_a"], m["R_b"] = sk.accuracy(net, test, h)
        np.savez_compressed(f + ".npz", pos=pos, s=s, alive=al, **net.p)
        json.dump({"shape": shape, "seed": seed, "kind": kind, "read": read,
                   **{k: float(v) for k, v in m.items()}}, open(f + ".json", "w"))
    return a, json.load(open(f + ".json")), time.time() - t

if __name__ == "__main__":
    tune = sys.argv[1:] == ["tune"]
    if tune:
        jobs = [("narrow", k, kind, r) for r in (0.02, 0.06)
                for kind, k in (("both", 100), ("both", 101), ("both", 102), ("sealed", 100))]
    else:
        jobs = [(s, k, kind, r) for k in range(40, 52) for s, kind, r in
                (("narrow", "both", READ), ("narrow", "both", 0), ("strip", "both", READ), ("narrow", "sealed", READ))]
    with ProcessPoolExecutor(8) as ex:
        for a, m, t in ex.map(job, jobs):
            show = ["accA", "accB", "alive", "small"] + (["mid"] if a[2] == "sealed" else [])
            print(a, *(f"{k}={m[k]:.2f}" for k in show) if tune else (), f"{t:.0f}s", flush=True)
