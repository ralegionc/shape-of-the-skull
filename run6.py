"""Round 6: container size and network size pulled apart.
`python run6.py tune` calibrates on seeds 100 to 102 and prints only accuracy and neurons used."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import skull as sk
from run2 import ITERS, HOT
from run5 import score

BIG, SMALL = 320, (60, 100, 150)  # places in the 300-neuron container (300 neurons, 20 outputs)
fit = lambda n: {"n": n}                                                # its own container
holes = lambda n: {"n": n, "room": BIG}                                 # big container, fixed empty places
roam = lambda n: {"n": n, "room": BIG, "roam": True}                    # big container, free to move
squeezed = lambda n: {"n": 300, "scale": ((n + 20) / BIG) ** .5}        # 300 neurons in the container of n
KINDS = {"fit": fit, "holes": holes, "roam": roam, "squeezed": squeezed}
ARMS = [("narrow", "fit", 300)] + [("narrow", k, n) for k in KINDS for n in SMALL] \
     + [("strip", k, n) for k in ("holes", "roam") for n in SMALL]
SEEDS = range(120, 132)
name = lambda shape, kind, n, seed, split="final": f"results/round6/{split}_{shape}_{kind}_{n}_{seed}"

def job(a):
    shape, kind, n, seed, split = a
    t, f = time.time(), name(*a)
    if not os.path.exists(f + ".json"):
        net, pos, test = sk.train(shape, seed, .06, iters=ITERS, hot=HOT, readout=.06, split=split, **KINDS[kind](n))
        np.savez_compressed(f + ".npz", pos=pos, **net.p)
        json.dump({"shape": shape, "kind": kind, "n": n, "seed": seed, **score(net, pos, test)}, open(f + ".json", "w"))
    return a, json.load(open(f + ".json")), time.time() - t

if __name__ == "__main__":
    os.makedirs("results/round6", exist_ok=True)
    tune = sys.argv[1:] == ["tune"]
    jobs = [(*arm, k, "calibrate" if tune else "final") for arm in ARMS if not tune or arm[:2] in (("narrow", "holes"), ("narrow", "roam"))
            for k in (range(100, 103) if tune else SEEDS)]
    with ProcessPoolExecutor(8) as ex:
        for a, m, t in ex.map(job, jobs):
            print(*a, f"accuracy {m['acc']:.3f} used {m['used']:.2f}" if tune else "", f"{t:.0f}s", flush=True)
