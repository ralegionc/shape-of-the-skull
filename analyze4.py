"""Score round 4."""
import json
import numpy as np
from scipy.stats import mannwhitneyu
import skull as sk

x, ya, yb = sk.pairs(*sk.load()[2:], 6000, np.random.default_rng(2))

def score(shape, i):
    f = f"results/round3/{shape}_{i}_both_0.06"
    z, r = np.load(f + ".npz"), json.load(open(f + ".json"))
    net = sk.Sheet(300, np.random.default_rng(0)); net.p = {k: z[k] for k in "UWbVc"}
    right = z["pos"][:, 0] > 0; h, o = right[:300], right[300:]
    got = {"own": [], "other": []}
    for half in (False, True):
        out = net.forward(x, h == half)[1]
        for y, s in ((ya, slice(0, 10)), (yb, slice(10, 20))):
            for key, grp in (("own", o[s] == half), ("other", o[s] != half)):
                c = np.flatnonzero(grp)
                if len(c) > 1:
                    q = np.isin(y, c)
                    got[key].append(((c[out[q][:, s][:, c].argmax(1)] == y[q]).mean(), 1 / len(c)))
    own, other = np.array(got["own"]).mean(0), np.array(got["other"]).mean(0)
    return own[0], own[1], other[0], other[1], abs(int(o[:10].sum()) - int(o[10:].sum())), r["cross"], (r["accA"] + r["accB"]) / 2

R = {s: np.array([score(s, i) for i in range(60, 72)]) for s in ("narrow", "strip")}
for s, v in R.items():
    print(f"\n{s}: whole-network accuracy {v[:, 6].mean():.3f}")
    print("  own   mean %.3f (chance %.3f)" % (v[:, 0].mean(), v[:, 1].mean()), np.sort(v[:, 0]).round(3))
    print("  other mean %.3f (chance %.3f)" % (v[:, 2].mean(), v[:, 3].mean()), np.sort(v[:, 2]).round(2))
    print("  d:", np.sort(v[:, 4]).astype(int), " wiring across: max %.4f mean %.4f" % (v[:, 5].max(), v[:, 5].mean()))
a, b = R["narrow"], R["strip"]
print("\nA1 own >= 0.95: %d of 12" % (a[:, 0] >= .95).sum())
print("A2 other minus chance: %+.3f" % (a[:, 2] - a[:, 3]).mean())
print("A3 dumbbell > strip: p=%.5f" % mannwhitneyu(a[:, 0], b[:, 0], alternative="greater")[1])
print("A4 d >= 8: %d of 12" % (a[:, 4] >= 8).sum())
