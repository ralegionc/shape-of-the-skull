"""Score round 5 and draw its figure."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

SEEDS = range(80, 92)
name = lambda s, n, p, k: f"results/round5/final_{s}_{n}_{p}_{k}"
arm = lambda s, n=300, p=.06: [json.load(open(name(s, n, p, k) + ".json")) for k in SEEDS]
col = lambda rs, k: np.array([r[k] for r in rs])
split = lambda r: r["acc"] - r["acc_cut"] < .02 and r["small"] >= .2

def show(label, rs):
    loss = 100 * (col(rs, "acc") - col(rs, "acc_cut"))
    print(f"{label:28s} split {sum(map(split, rs)):2d}/12 | accuracy {col(rs,'acc').mean():.3f} used {col(rs,'used').mean():.2f} "
          f"smaller half {col(rs,'small').min():.2f}+ | crossing {col(rs,'cross').mean():6.2%} | points lost by cutting: "
          f"median {np.median(loss):.1f}, max {loss.max():.1f} | neck places used {col(rs,'neck_used').mean():.1f} of {col(rs,'neck_places').mean():.1f}")

SIZES, WIDTHS, PRICES = (40, 60, 100, 150, 300), (("narrow", .1), ("dumbbell", .3), ("neck50", .5), ("neck70", .7)), (.03, .06, .12)
for s in ("narrow", "strip"):
    for n in SIZES: show(f"{s} {n} neurons", arm(s, n))
for s, w in WIDTHS: show(f"neck half-width {w}", arm(s))
for p in PRICES: show(f"narrow, price {p}", arm("narrow", 300, p))
x = np.repeat([w for _, w in WIDTHS], 12); y = np.concatenate([col(arm(s), "cross") for s, _ in WIDTHS])
print("C3 Spearman rho %.2f p=%.2g" % tuple(spearmanr(x, y, alternative="greater")))

BG, OR, BL, GR = "#0b0e17", "#ff8a3d", "#35c9ff", "#aab3c8"
fig = plt.figure(figsize=(18, 9), facecolor=BG)
gs = fig.add_gridspec(2, 4, height_ratios=[.62, 1], left=.05, right=.98, top=.84, bottom=.08, hspace=.3, wspace=.28)
for j, n in enumerate((60, 100, 150, 300)):  # first seed of each size, drawn with its wires
    ax = fig.add_subplot(gs[0, j]); ax.set_facecolor(BG); ax.axis("off"); ax.set_aspect("equal")
    z = np.load(name("narrow", n, .06, 80) + ".npz"); p = z["pos"]
    M = np.vstack([np.abs(z["W"]), np.abs(z["V"])])
    for a, b in np.argwhere(M > .03):
        cross = (p[a, 0] > 0) != (p[b, 0] > 0)
        ax.plot(*p[[a, b]].T, color=OR if cross else BL, lw=1.6 if cross else .6, alpha=.95 if cross else .45, zorder=3 if cross else 1)
    ax.scatter(*p[:n].T, s=9, color="white", lw=0, zorder=4)
    ax.scatter(*p[n:].T, s=26, marker="D", color="white", ec=BG, lw=.6, zorder=5)
    q = json.load(open(name("narrow", n, .06, 80) + ".json"))
    ax.set_title(f"{n} neurons: cutting costs {max(0, 100 * (q['acc'] - q['acc_cut'])):.0f} points", color="white", fontsize=12)
def panel(spec, xs, groups, xlabel, title, ticks):
    ax = fig.add_subplot(spec); ax.set_facecolor(BG)
    for lab, c, arms, dx in groups:
        for i, (x0, rs) in enumerate(zip(xs, arms)):
            loss = 100 * (col(rs, "acc") - col(rs, "acc_cut"))
            jit = np.linspace(-.13, .13, 12)
            ax.scatter(x0 + dx + jit, loss, s=26, color=c, alpha=.75, lw=0, label=lab if i == 0 else None)
            ax.plot([x0 + dx - .17, x0 + dx + .17], [np.median(loss)] * 2, color="white", lw=2)
    ax.axhline(2, color=GR, lw=1, ls=(0, (4, 4)))
    ax.set_xticks(xs, ticks); ax.tick_params(colors=GR); ax.set_ylim(-3, 92)
    for q in ax.spines.values(): q.set_visible(False)
    ax.grid(axis="y", color="#1d2438"); ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=GR, fontsize=12); ax.set_title(title, color="white", fontsize=14, loc="left")
    return ax
a = panel(gs[1, :2], range(5), [("narrow neck", BL, [arm("narrow", n) for n in SIZES], -.2), ("strip, no neck", OR, [arm("strip", n) for n in SIZES], .2)],
          "neurons", "Accuracy points lost when every wire across the middle is cut", SIZES)
a.legend(frameon=False, labelcolor="white", fontsize=12, loc="upper right", ncols=2)
panel(gs[1, 2], range(4), [("", BL, [arm(s) for s, _ in WIDTHS], 0)], "neck half-width (bell radius = 1)", "Wider necks, 300 neurons", [w for _, w in WIDTHS])
panel(gs[1, 3], range(3), [("", BL, [arm("narrow", 300, p) for p in PRICES], 0)], "price of wire", "Cheaper and dearer wire", PRICES)
fig.text(.05, .935, "When does one network become two?", color="white", fontsize=23, weight="bold")
fig.text(.05, .875, "Top: wires inside a narrow-neck container; orange wires cross the middle, diamonds are output units (first random seed, not picked).\n"
         "Bottom: one dot per network, white bar is the median, dashed line is the limit for 'split'.", color=GR, fontsize=12.5)
fig.savefig("figures/skulls_round5.png", dpi=110, facecolor=BG)
