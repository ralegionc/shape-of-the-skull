"""Main run. Each result is saved on its own, so an interrupted run resumes."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import skull as sk

LAM, ITERS = 0.06, 3000

def job(a):
    shape, seed, lam = a
    f = f"results/{shape}_{seed}_{'cost' if lam else 'free'}"
    if not os.path.exists(f + ".json"):
        net, pos, test = sk.train(shape, seed, lam, iters=ITERS, swaps=lam > 0)
        m, s, alive = sk.measure(net, pos, test, seed)
        np.savez_compressed(f + ".npz", pos=pos, s=s, alive=alive, W=net.p["W"])
        json.dump({"shape": shape, "seed": seed, "lam": lam,
                   **{k: float(v) for k, v in m.items()}}, open(f + ".json", "w"))
    return f

if __name__ == "__main__":
    jobs = [(s, k, LAM) for k in range(12) for s in ("disc", "dumbbell", "strip")]
    jobs += [(s, k, 0) for k in range(4) for s in ("disc", "dumbbell")]
    with ProcessPoolExecutor(8) as ex:
        for f in ex.map(job, jobs):
            print(f, flush=True)
