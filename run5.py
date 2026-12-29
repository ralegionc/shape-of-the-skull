"""Round 5: fewer neurons, other neck widths, other wiring prices, unseen test images.
`python run5.py tune` calibrates on seeds 100 to 102 and never prints wiring across the neck."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import skull as sk
from run2 import ITERS, HOT

def used(net, X):
    """A neuron is used if its output varies at some step AND a wire carries that step
    onward (step 0 to 2 through W, step 3 through V), wires above 0.01 only."""
    hs = net.forward(X)[0]
    out = [(np.abs(net.p["W"]) > .01).any(0)] * net.steps + [(np.abs(net.p["V"]) > .01).any(0)]
    return np.any([(h.std(0) > 1e-3) & o for h, o in zip(hs, out)], 0)

def score(net, pos, test):
    n = len(pos) - 20
    x = sk.pairs(*test, 1000, np.random.default_rng(3))[0]
    u, right = used(net, x), pos[:, 0] > 0
    h, o = right[:n], right[n:]
    W, V = np.abs(net.p["W"]), np.abs(net.p["V"])
    xW, xV = h[:, None] != h, o[:, None] != h
    m = {"acc": np.mean(sk.accuracy(net, test)), "used": u.mean(),
         "small": min(h[u].mean(), 1 - h[u].mean()),
         "cross": (W[xW].sum() + V[xV].sum()) / (W.sum() + V.sum())}
    # the neck: the stretch between the bells of the narrow dumbbell
    gap = np.abs(pos[:, 0]) < 0.355 * np.abs(pos[:, 0]).max() / 2.35
    m["neck_places"], m["neck_used"] = int(gap.sum()), int(u[gap[:n]].sum() + gap[n:].sum())
    keep = {k: net.p[k].copy() for k in "WV"}
    net.p["W"][xW] = 0; net.p["V"][xV] = 0
    m["acc_cut"] = np.mean(sk.accuracy(net, test))
    net.p.update(keep)
    return {k: float(v) for k, v in m.items()}

def job(a):
    shape, n, price, seed, split = a
    t = time.time()
    f = f"results/round5/{split}_{shape}_{n}_{price}_{seed}"
    if not os.path.exists(f + ".json"):
        net, pos, test = sk.train(shape, seed, price, n=n, iters=ITERS, hot=HOT, readout=price, split=split)
        np.savez_compressed(f + ".npz", pos=pos, **net.p)
        json.dump({"shape": shape, "n": n, "price": price, "seed": seed, **score(net, pos, test)}, open(f + ".json", "w"))
    return a, json.load(open(f + ".json")), time.time() - t

SMALL = (40, 60, 100, 150)
ARMS = [("narrow", 300, .06), ("strip", 300, .06)] + [(s, n, .06) for n in SMALL for s in ("narrow", "strip")] \
     + [(s, 300, .06) for s in ("dumbbell", "neck50", "neck70")] + [("narrow", 300, .03), ("narrow", 300, .12)]

if __name__ == "__main__":
    tune = sys.argv[1:] == ["tune"]
    if tune:
        jobs = [("narrow", n, .06, k, "calibrate") for n in (40, 60, 100, 150) for k in (100, 101, 102)]
        jobs += [("narrow", 300, p, 100, "calibrate") for p in (.03, .12)] + [("narrow", 300, .06, 100, "calibrate")]
        jobs.sort(key=lambda j: -j[1])
    else:
        jobs = [(*arm, k, "final") for arm in sorted(ARMS, key=lambda a: -a[1]) for k in range(80, 92)]
    with ProcessPoolExecutor(8) as ex:
        for a, m, t in ex.map(job, jobs):
            print(*a, f"accuracy {m['acc']:.3f} used {m['used']:.2f}" if tune else "", f"{t:.0f}s", flush=True)
