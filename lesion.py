"""Exploratory. Retrain the 12 ordinary dumbbells (same seeds), then silence each half."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import skull as sk
from run2 import LAM, ITERS, HOT

def job(seed):
    net, pos, test = sk.train("narrow", seed, LAM, iters=ITERS, hot=HOT)
    d = np.load(f"results/round2/narrow_{seed}_both.npz")
    same = np.array_equal(pos, d["pos"]) and np.array_equal(net.p["W"], d["W"])
    left = pos[:, 0] < 0
    return seed, same, sk.accuracy(net, test, left), sk.accuracy(net, test, ~left)

if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(job, range(20, 32)))
    print("accuracy on (left digit, right digit), 0.10 = chance")
    for s, same, a, b in R:
        print(s, "reproduced" if same else "DIFFERS", "left half alone (%.2f, %.2f)" % a, "right half alone (%.2f, %.2f)" % b)
    v = np.array([[a, b] for _, _, a, b in R]).reshape(-1, 2)
    print("a half alone: its better digit %.2f, its worse digit %.2f; worse digit ranges %.2f to %.2f"
          % (v.max(1).mean(), v.min(1).mean(), v.min(1).min(), v.min(1).max()))
