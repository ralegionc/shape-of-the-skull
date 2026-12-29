"""Exploratory, after the main run. Weights stay fixed; only positions change.
Is a layout split at the neck shorter than the one training settled into?"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import skull as sk

def job(seed):
    d = np.load(f"results/dumbbell_{seed}_cost.npz")
    W, pos, s, al = d["W"], d["pos"].copy(), d["s"], d["alive"]
    cost = lambda p: float((np.abs(W) * sk.distances(p)).sum())
    tidy = lambda p: sk.swap(W, p.copy(), 5000)
    def across(key):
        p = np.empty_like(pos); p[np.argsort(key)] = pos[np.argsort(pos[:, 0])]
        return p
    S = np.abs(W) + np.abs(W).T
    lap = np.diag(S.sum(1) + 1e-3) - S
    fied = np.linalg.eigh(lap)[1][:, 1]
    rng = np.random.default_rng(seed)
    rand = [tidy(pos[rng.permutation(300)]) for _ in range(5)]
    lab = s > 0
    out = {"trained": tidy(pos), "neck split": tidy(across(s)), "wiring order": tidy(across(fied)),
           "random": min(rand, key=cost)}
    # share of wiring that joins neurons of different tasks, against shuffled labels
    a = al.nonzero()[0]; T = S[np.ix_(a, a)]; L = lab[a]
    mix = T[L[:, None] != L].sum() / T.sum()
    return seed, {k: (cost(p), sk.best_cut(p[al], lab[al])) for k, p in out.items()}, mix

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(job, range(12)))
    for seed, r, mix in rows:
        base = r["trained"][0]
        print(seed, " | ".join(f"{k}: {c/base:.3f} cut {b[0]:.2f} ang {b[1]}" for k, (c, b) in r.items()), f"| cross-task wiring {mix:.2f}")
    for k in rows[0][1]:
        print(k, "mean relative wiring %.3f" % np.mean([r[k][0] / r["trained"][0] for _, r, _ in rows]))
