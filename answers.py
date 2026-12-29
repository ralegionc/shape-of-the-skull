"""Exploratory, suggested by round 3. Does each half own certain answers outright?
Silence one half, then ask the other about the answers whose output units it holds,
and about the answers held by the silenced half. Choice is among that group only."""
import numpy as np
import skull as sk

Xte, yte = sk.load()[2:]
x, ya, yb = sk.pairs(Xte, yte, 6000, np.random.default_rng(2))
rows = {"own": [], "other": [], "chance_own": [], "chance_other": []}
reach, tot = [], []
for i in range(40, 52):
    z = np.load(f"results/round3/narrow_{i}_both_0.06.npz")
    net = sk.Sheet(300, np.random.default_rng(0)); net.p = {k: z[k] for k in "UWbVc"}
    right = z["pos"][:, 0] > 0; h, o = right[:300], right[300:]
    V = np.abs(z["V"]); tot.append(V[o[:, None] == h].sum() / V.sum())
    for half in (False, True):
        out = net.forward(x, h == half)[1]
        for y, s in ((ya, slice(0, 10)), (yb, slice(10, 20))):
            own = o[s] == half
            for key, grp in (("own", own), ("other", ~own)):
                c = np.flatnonzero(grp)
                if len(c) < 2: continue
                q = np.isin(y, c)
                rows[key].append((c[out[q][:, s][:, c].argmax(1)] == y[q]).mean())
                rows["chance_" + key].append(1 / len(c))
print("readout wiring that stays inside its own half: %.4f" % np.mean(tot))
for k, v in rows.items():
    print(k, "mean %.3f min %.3f max %.3f (n=%d)" % (np.mean(v), min(v), max(v), len(v)))
