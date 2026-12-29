"""Score round 3 and draw its figure."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import mannwhitneyu, wilcoxon

SEEDS = range(40, 52)
G = {"paid": ("narrow", "both", 0.06), "free": ("narrow", "both", 0),
     "strip": ("strip", "both", 0.06), "sealed": ("narrow", "sealed", 0.06)}
name = lambda g, i: "results/round3/%s_%d_%s_%s" % (G[g][0], i, G[g][1], G[g][2])
R = {g: [json.load(open(name(g, i) + ".json")) for i in SEEDS] for g in G}
col = lambda g, k: np.array([r[k] for r in R[g]])

for g in ("sealed", "paid", "free", "strip"):
    print(f"\n{g}: accuracy %.3f active %.0f one-task %.2f neighbours %.2f smaller half %.2f (min %.2f)" % (
        ((col(g, "accA") + col(g, "accB")) / 2).mean(), col(g, "alive").mean(), col(g, "pure").mean(),
        col(g, "neigh").mean(), col(g, "small").mean(), col(g, "small").min()))
    print("  midline mean %.3f" % col(g, "mid").mean(), np.sort(col(g, "mid")).round(2), ">=0.9:", (col(g, "mid") >= .9).sum())
    print("  wiring across the middle: neurons", np.sort(col(g, "cross")).round(4), "readout mean %.3f" % col(g, "crossV").mean())
    H = np.array([[(r["L_a"], r["L_b"]), (r["R_a"], r["R_b"])] for r in R[g]]).reshape(-1, 2)
    print("  one half alone: better digit %.2f, worse digit %.2f" % (H.max(1).mean(), H.min(1).mean()))
    # where do the ten output units of each digit live?
    o = np.array([np.load(name(g, i) + ".npz")["pos"][300:, 0] > 0 for i in SEEDS])
    print("  left-digit outputs in right half:", o[:, :10].sum(1), "| right-digit outputs:", o[:, 10:].sum(1))
d = col("paid", "mid") - col("free", "mid")
b = np.random.default_rng(0).choice(d, (20000, 12)).mean(1)
print("\nS1 paid > free: mean %+.3f (95%% %.3f to %.3f), p=%.4f" % (d.mean(), *np.quantile(b, [.025, .975]), wilcoxon(d, alternative="greater")[1]))
print("S3 dumbbell > strip: p=%.4f" % mannwhitneyu(col("paid", "mid"), col("strip", "mid"), alternative="greater")[1])
print("S4 free dumbbells with <1%% crossing: %d" % (col("free", "cross") < .01).sum())

BG = "#0b0e17"
cm = LinearSegmentedColormap.from_list("task", ["#35c9ff", "#3a4060", "#ff8a3d"])
fig, axs = plt.subplots(4, 6, figsize=(18, 9.6), facecolor=BG,
                        gridspec_kw=dict(hspace=.3, wspace=.05, left=.03, right=.97, top=.82, bottom=.03))
for row, (g, title) in zip(axs, [("sealed", "Two sealed networks, paid readout"), ("free", "One network, free readout"),
                                 ("paid", "One network, paid readout"), ("strip", "One network, paid readout, no neck")]):
    for ax, i in zip(row, SEEDS):
        ax.set_facecolor(BG); ax.axis("off"); ax.set_aspect("equal")
        z = np.load(name(g, i) + ".npz"); p, sel, al = z["pos"], z["s"], z["alive"]; h = p[:300]
        ax.scatter(*h[~al].T, s=9, color="#262d45", lw=0)
        ax.scatter(*h[al].T, s=110, c=sel[al], cmap=cm, vmin=-1, vmax=1, alpha=.16, lw=0)
        ax.scatter(*h[al].T, s=22, c=sel[al], cmap=cm, vmin=-1, vmax=1, lw=0)
        if G[g][2]:
            ax.scatter(*p[300:].T, s=52, c=["#ff8a3d"] * 10 + ["#35c9ff"] * 10, marker="D", ec="white", lw=1)
        ax.set_xlim(-18, 18); ax.set_ylim(-7.8, 7.8)
    fig.text(.03, row[0].get_position().y1 + .01, title, color="white", fontsize=14)
fig.text(.03, .94, "Does the shape of the skull decide the anatomy of the mind?", color="white", fontsize=23, weight="bold")
fig.text(.03, .895, "Each dot is a neuron. Orange responds to the left digit, blue to the right digit, grey to both; tiny dark dots are silent after the first step. "
         "Diamonds are output units. Columns are the first random seeds, not picked.", color="#aab3c8", fontsize=12.5)
fig.savefig("figures/skulls_round3.png", dpi=110, facecolor=BG)
