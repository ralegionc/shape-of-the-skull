"""How connected is the trained wiring? Counts islands among the active neurons."""
import glob
import numpy as np
from scipy.sparse.csgraph import connected_components
for f in sorted(glob.glob("results/round2/*_10*.npz")) + sorted(glob.glob("results/dumbbell_[01]_cost.npz")):
    d = np.load(f); a = d["alive"]; W = np.abs(d["W"][np.ix_(a, a)])
    row = []
    for th in (0, 0.05, 0.2):
        A = W > th
        n, l = connected_components(A, directed=False)
        row.append(f">{th}: {A.sum(1).mean():.1f} wires each, {n} islands, biggest {np.bincount(l).max()}/{a.sum()}")
    print(f[8:-4], " | ".join(row))
