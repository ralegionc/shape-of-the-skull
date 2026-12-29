"""Does annealing find shorter layouts than greedy swapping? Round 1 weights, fixed."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import skull as sk

HOT = (0.03, 0.1, 0.3, 1.0)

def job(seed):
    d = np.load(f"results/dumbbell_{seed}_cost.npz")
    W, pos = d["W"], d["pos"]
    cost = lambda p: float((np.abs(W) * sk.distances(p)).sum())
    rng = np.random.default_rng(seed)
    start = pos[rng.permutation(300)]
    base = cost(sk.swap(W, pos.copy(), 5000))
    out = [cost(sk.swap(W, start.copy(), 5000)) / base]
    for hot in HOT:
        p = start
        for c in np.linspace(1, 0, 50):
            p = sk.anneal(W, p, hot * c**2, 6000, rng)
        out.append(cost(sk.swap(W, p.copy(), 5000)) / base)
    return out

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        R = np.array(list(ex.map(job, range(6))))
    print("wiring relative to the trained layout; columns: greedy, then anneal at", HOT)
    print(R.round(2)); print("mean", R.mean(0).round(3))
