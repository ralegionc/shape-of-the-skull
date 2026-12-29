"""Score round 2 and draw its figure."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import mannwhitneyu

R = [json.load(open(f)) for f in glob.glob("results/round2/*.json")]
get = lambda s, k: sorted((r for r in R if r["shape"] == s and r.get("kind") == k and 20 <= r["seed"] < 32), key=lambda r: r["seed"])
col = lambda rs, k: np.array([r[k] for r in rs])

def cross_wiring(s, k, seed):
    d = np.load(f"results/round2/{s}_{seed}_{k}.npz")
    a, W = d["alive"], np.abs(d["W"]); L = d["s"][a] > 0; T = W[np.ix_(a, a)]
    return T[L[:, None] != L].sum() / T.sum()

for s, k in [("narrow", "sealed"), ("narrow", "both"), ("strip", "both")]:
    rs = get(s, k); tilt = np.minimum(col(rs, "angle"), 180 - col(rs, "angle"))
    print(f"\n{s} {k}, {len(rs)} runs")
    print("  accuracy %.3f active %.0f cut %.3f (null95 %.3f) neighbours %.3f wire length %.2f one-task %.2f wiring %.0f" % tuple(
        np.mean(v) for v in ((col(rs, "accA") + col(rs, "accB")) / 2, *(col(rs, q) for q in
        ("alive", "cut", "cut_null95", "neigh", "mean_len", "pure", "wiring")))))
    print("  beats shuffled labels %d; midline mean %.3f:" % ((col(rs, "cut") > col(rs, "cut_null95")).sum(), col(rs, "mid").mean()), np.sort(col(rs, "mid")).round(2))
    print("  tilt within 30: %d" % (tilt <= 30).sum(), np.sort(tilt).astype(int))
    print("  wiring that joins neurons of different tasks: %.2f" % np.mean([cross_wiring(s, k, r["seed"]) for r in rs]))
a, b = col(get("narrow", "both"), "mid"), col(get("strip", "both"), "mid")
print("\nQ2 midline dumbbell > strip: p=%.4f" % mannwhitneyu(a, b, alternative="greater")[1])

BG = "#0b0e17"
cm = LinearSegmentedColormap.from_list("task", ["#35c9ff", "#3a4060", "#ff8a3d"])
fig, axs = plt.subplots(3, 6, figsize=(18, 7.6), facecolor=BG,
                        gridspec_kw=dict(hspace=.3, wspace=.05, left=.03, right=.97, top=.78, bottom=.03))
for row, (s, k, title) in zip(axs, [("narrow", "sealed", "Two sealed networks, no shared wires"),
                                   ("narrow", "both", "One ordinary network"),
                                   ("strip", "both", "One ordinary network, no neck")]):
    for ax in row:
        ax.set_facecolor(BG); ax.axis("off"); ax.set_aspect("equal")
    for ax, r in zip(row, get(s, k)[:6]):
        d = np.load(f"results/round2/{s}_{r['seed']}_{k}.npz"); p, sel, al = d["pos"], d["s"], d["alive"]
        ax.scatter(*p[~al].T, s=9, color="#262d45", lw=0)
        ax.scatter(*p[al].T, s=120, c=sel[al], cmap=cm, vmin=-1, vmax=1, alpha=.16, lw=0)
        ax.scatter(*p[al].T, s=24, c=sel[al], cmap=cm, vmin=-1, vmax=1, lw=0)
        ax.set_xlim(-17.5, 17.5); ax.set_ylim(-7.6, 7.6)
    fig.text(.03, row[0].get_position().y1 + .012, title, color="white", fontsize=14)
fig.text(.03, .925, "Does the shape of the skull decide the anatomy of the mind?", color="white", fontsize=23, weight="bold")
fig.text(.03, .87, "Each dot is a neuron. Orange responds to the left digit, blue to the right digit, grey to both; tiny dark dots are silent after the first step. "
         "Columns are the first random seeds, not picked.", color="#aab3c8", fontsize=12.5)
fig.savefig("figures/skulls_round2.png", dpi=110, facecolor=BG)
