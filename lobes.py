"""Exploratory, suggested by the round 2 figure. Does the network itself divide at
the neck, even though the tasks do not? Compares wiring across the container's middle."""
import numpy as np
from scipy.stats import mannwhitneyu

def look(s, k):
    out = []
    for i in range(20, 32):
        d = np.load(f"results/round2/{s}_{i}_{k}.npz")
        p, a, W = d["pos"], d["alive"], np.abs(d["W"])
        right = p[:, 0] > 0
        T = W[np.ix_(a, a)]; r = right[a]
        cross = T[r[:, None] != r].sum() / T.sum()
        mid = np.abs(p[:, 0]) < 2.4  # the narrow neck spans about 2.4 spacings each side
        L = d["s"][a] > 0
        fewer = min(min(L[r].mean(), 1 - L[r].mean()), min(L[~r].mean(), 1 - L[~r].mean()))
        out.append((cross, a[mid].mean(), a[~mid].mean(), min(r.mean(), 1 - r.mean()), fewer))
    return np.array(out)

A = {n: look(*n) for n in (("narrow", "both"), ("strip", "both"), ("narrow", "sealed"))}
print("columns: wiring across the middle, active share in middle, active share elsewhere,\n"
      "         smaller half's share of neurons, rarer task's share in the purer half")
for n, v in A.items():
    print(n, v.mean(0).round(3), "| across, sorted:", np.sort(v[:, 0]).round(3))
a, b = A["narrow", "both"][:, 0], A["strip", "both"][:, 0]
print("across the middle, dumbbell < strip: p=%.5f" % mannwhitneyu(a, b, alternative="less")[1])
