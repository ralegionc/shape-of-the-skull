"""Review check, rounds 3 and 4 (24 dumbbells, 24 strips, paid readout).
1. Remove every wire that crosses a line and see whether the network notices.
   The line is the middle, and also the straight line crossed by the least wiring
   (any angle or position that leaves at least 30% of active neurons on each side).
2. Is each half's mix of answers what random sharing would give?"""
import numpy as np
import skull as sk

SEEDS = list(range(40, 52)) + list(range(60, 72))
test = sk.load()[2:]
rng = np.random.default_rng(0)

def cut(z, side, score=True):
    h, o = side[:300], side[300:]
    x1, x2 = h[:, None] != h, o[:, None] != h
    W, V = np.abs(z["W"]), np.abs(z["V"])
    share = (W[x1].sum() + V[x2].sum()) / (W.sum() + V.sum())
    if not score:
        return share
    net = sk.Sheet(300, np.random.default_rng(0)); net.p = {k: z[k].copy() for k in "UWbVc"}
    net.p["W"][x1] = 0; net.p["V"][x2] = 0
    return share, np.mean(sk.accuracy(net, test))

for shape in ("narrow", "strip"):
    rows, d, dr = [], [], []
    for i in SEEDS:
        z = dict(np.load(f"results/round3/{shape}_{i}_both_0.06.npz"))
        pos, al = z["pos"], z["alive"]
        full = cut(z, np.ones(320, bool))[1]
        mid = cut(z, pos[:, 0] > 0)
        best = (9, None)
        for t in np.deg2rad(np.arange(0, 180, 10)):
            p = pos @ [np.cos(t), np.sin(t)]
            for q in np.quantile(p[:300][al], np.linspace(.3, .7, 9)):
                share = cut(z, p > q, score=False)
                if share < best[0]:
                    best = (share, p > q)
        best = cut(z, best[1])
        rows.append((full, *mid, *best))
        o = pos[300:, 0] > 0
        d.append(abs(int(o[:10].sum()) - int(o[10:].sum())))
        dr.append([abs(int(q[:10].sum()) - int(q[10:].sum())) for q in (rng.permutation(o) for _ in range(2000))])
    r = np.array(rows)
    print(f"{shape}: accuracy whole {r[:,0].mean():.3f} | cut at the middle: {r[:,1].mean():.2%} of wiring, accuracy {r[:,2].mean():.3f}, "
          f"largest loss {(r[:,0]-r[:,2]).max():.3f} | cut at the thinnest line: {r[:,3].mean():.2%} (least {r[:,3].min():.2%}), accuracy {r[:,4].mean():.3f}")
    null = np.array(dr).mean(0)
    print(f"  digit imbalance between halves: mean {np.mean(d):.2f}, random sharing {null.mean():.2f}, p(random is at least this uneven) = {(null >= np.mean(d)).mean():.3f}")
