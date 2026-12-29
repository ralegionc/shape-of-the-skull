"""Pick the wiring cost on seeds that the main run never uses."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time
from concurrent.futures import ProcessPoolExecutor
import skull as sk

def job(a):
    shape, seed, lam, iters = a
    t = time.time()
    net, pos, test = sk.train(shape, seed, lam, iters=iters, swaps=lam > 0)
    return a, sk.measure(net, pos, test, perms=20)[0], time.time() - t

if __name__ == "__main__":
    iters = int(sys.argv[1])
    lams = [float(v) for v in sys.argv[2:]]
    jobs = [(s, k, l, iters) for l in lams for s in ("disc", "dumbbell") for k in (100, 101)]
    with ProcessPoolExecutor(8) as ex:
        for a, m, t in ex.map(job, jobs):
            print(a, " ".join(f"{k}={float(m[k]):.2f}" for k in
                  ("accA", "accB", "alive", "shareA", "pure", "cut", "cut_null95", "neigh", "mean_len", "wires")), f"{t:.0f}s", flush=True)
