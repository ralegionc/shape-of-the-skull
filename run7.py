"""Round 7: more work per neuron, why the answers are shared out, and other tasks.
`python run7.py tune` calibrates on seeds 100 to 102 and prints only accuracy and neurons used."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import skull as sk
from letters import letters
from run2 import ITERS, HOT
from run5 import used

KINDS = {
    "digits2": {},
    "digits3": {"tasks": 3},
    "digits4": {"tasks": 4},
    # twice the neurons, squeezed into the same container as digits4
    "digits4_600": {"tasks": 4, "n": 600, "scale": (340 / 640) ** .5},
    "planted": {"plant": True},                          # outputs start sorted by digit
    "one": {"one_digit": True},                          # each neuron sees one digit only
    "one_planted": {"one_digit": True, "plant": True},   # and everything starts sorted
    "letters": {"fan_in": 16, "letters": True},
    "unequal": {"noise": .5},                            # the right digit is much harder to read
}
ARMS = [("narrow", k) for k in KINDS] + [("strip", k) for k in ("digits2", "digits4", "letters", "unequal")]
SEEDS = range(140, 152)
name = lambda shape, kind, seed, split="fresh": f"results/round7/{split}_{shape}_{kind}_{seed}"

def score(net, pos, test, train):
    n = len(net.p["W"])
    x, *ys = sk.pairs(*test, 1000, np.random.default_rng(3), net.tasks, net.noise)
    u, right = used(net, x), pos[:, 0] > 0
    h, o = right[:n], right[n:]
    W, V = np.abs(net.p["W"]), np.abs(net.p["V"])
    xW, xV = h[:, None] != h, o[:, None] != h
    acc = sk.accuracy(net, test)
    D = sk.distances(pos)
    wire = .06 * ((W * D[:n, :n]).sum() + (V * D[n:, :n]).sum())
    fit = net.loss_grad(*sk.pairs(*train, 4000, np.random.default_rng(4), net.tasks, net.noise))[0]
    m = {"acc": np.mean(acc), "acc_first": acc[0], "acc_last": acc[-1], "used": u.mean(), "n_used": u.sum(),
         "small": min(h[u].mean(), 1 - h[u].mean()), "cross": (W[xW].sum() + V[xV].sum()) / (W.sum() + V.sum()),
         "loss": fit, "wire": wire, "right_first": o[:10].sum(), "right_last": o[-10:].sum(), "right_all": o.sum()}
    keep = {k: net.p[k].copy() for k in "WV"}
    net.p["W"][xW] = 0; net.p["V"][xV] = 0
    m["acc_cut"] = np.mean(sk.accuracy(net, test))
    net.p.update(keep)
    return {k: float(v) for k, v in m.items()}

def job(a):
    shape, kind, seed, split = a
    t, f = time.time(), name(*a)
    if not os.path.exists(f + ".json"):
        kw = dict(KINDS[kind])
        data = letters(seed=0 if split == "fresh" else 1) if kw.pop("letters", False) else sk.load(split=split)
        net, pos, test = sk.train(shape, seed, .06, iters=ITERS, hot=HOT, readout=.06, data=data, **kw)
        np.savez_compressed(f + ".npz", pos=pos, **net.p)
        json.dump({"shape": shape, "kind": kind, "seed": seed, **score(net, pos, test, data[:2])}, open(f + ".json", "w"))
    return a, json.load(open(f + ".json")), time.time() - t

if __name__ == "__main__":
    os.makedirs("results/round7", exist_ok=True)
    tune = sys.argv[1:] == ["tune"]
    jobs = [("narrow", k, s, "calibrate7") for k in sorted(KINDS, key=lambda k: -KINDS[k].get("n", 0)) for s in range(100, 103)] if tune \
        else [(*a, s, "fresh") for a in sorted(ARMS, key=lambda a: -KINDS[a[1]].get("n", 0)) for s in SEEDS]
    with ProcessPoolExecutor(8) as ex:
        for a, m, t in ex.map(job, jobs):
            print(*a, f"first {m['acc_first']:.3f} last {m['acc_last']:.3f} used {m['used']:.2f} ({m['n_used']:.0f})" if tune else "", f"{t:.0f}s", flush=True)
