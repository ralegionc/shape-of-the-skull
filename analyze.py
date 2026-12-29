"""Score the predictions and draw the figure."""
import glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import mannwhitneyu

R = [json.load(open(f)) for f in sorted(glob.glob("results/*.json"))]
get = lambda s, cost=True: sorted((r for r in R if r["shape"] == s and (r["lam"] > 0) == cost), key=lambda r: r["seed"])
col = lambda rs, k: np.array([r[k] for r in rs])
tilt = lambda rs: np.minimum(col(rs, "angle"), 180 - col(rs, "angle"))

def rayleigh(deg):
    z = np.exp(2j * np.deg2rad(deg)); n = len(z)
    sim = np.exp(2j * np.pi * np.random.default_rng(0).random((20000, n)))
    return abs(z.mean()), (np.abs(sim.mean(1)) >= abs(z.mean())).mean()

for s, c in [("disc", 1), ("dumbbell", 1), ("strip", 1), ("disc", 0), ("dumbbell", 0)]:
    rs = get(s, bool(c))
    print(f"\n{s} {'with' if c else 'WITHOUT'} wiring cost, {len(rs)} runs")
    print("  accuracy %.3f  active %.0f  cut %.3f (null95 %.3f)  neighbours agree %.3f  wire length %.2f" % (
        np.mean((col(rs, "accA") + col(rs, "accB")) / 2), col(rs, "alive").mean(), col(rs, "cut").mean(),
        col(rs, "cut_null95").mean(), col(rs, "neigh").mean(), col(rs, "mean_len").mean()))
    print("  beats shuffled labels: %d/%d" % ((col(rs, "cut") > col(rs, "cut_null95")).sum(), len(rs)))
    print("  tilt from 0:", np.sort(tilt(rs)).astype(int), " within 30: %d" % (tilt(rs) <= 30).sum())
    print("  |offset|:", np.sort(np.abs(col(rs, "offset"))).round(1))
    print("  cuts:", np.sort(col(rs, "cut")).round(2))
    print("  strongly one-task neurons: %.2f" % col(rs, "pure").mean())
    print("  silence left-digit neurons:  left %.2f right %.2f | silence right-digit neurons: left %.2f right %.2f" % tuple(
        col(rs, k).mean() for k in ("lesA_A", "lesA_B", "lesB_A", "lesB_B")))
print("\nP3 disc Rayleigh r=%.2f p=%.3f" % rayleigh(col(get("disc"), "angle")))
print("P4 dumbbell cut > strip cut: p=%.4f" % mannwhitneyu(col(get("dumbbell"), "cut"), col(get("strip"), "cut"), alternative="greater")[1])
print("   strip Rayleigh r=%.2f p=%.3f" % rayleigh(col(get("strip"), "angle")))

BG = "#0b0e17"
cm = LinearSegmentedColormap.from_list("task", ["#35c9ff", "#3a4060", "#ff8a3d"])
fig, axs = plt.subplots(4, 6, figsize=(18, 9.8), facecolor=BG,
                        gridspec_kw=dict(height_ratios=[1.75, 1, 1, 1], hspace=.16, wspace=.05, left=.03, right=.97, top=.85, bottom=.05))
rows = [("disc", True, "Disc"), ("dumbbell", True, "Dumbbell"), ("strip", True, "Strip (control)"), ("dumbbell", False, "Dumbbell, wire is free")]
for ax_row, (s, c, title) in zip(axs, rows):
    for ax in ax_row:
        ax.set_facecolor(BG); ax.axis("off"); ax.set_aspect("equal")
    for ax, r in zip(ax_row, get(s, c)[:6]):
        d = np.load(f"results/{s}_{r['seed']}_{'cost' if c else 'free'}.npz")
        p, sel, al = d["pos"], d["s"], d["alive"]
        ax.scatter(*p[~al].T, s=9, color="#20263a", lw=0)
        ax.scatter(*p[al].T, s=120, c=sel[al], cmap=cm, vmin=-1, vmax=1, alpha=.16, lw=0)
        ax.scatter(*p[al].T, s=24, c=sel[al], cmap=cm, vmin=-1, vmax=1, lw=0)
        lim = 1.05 * np.abs(p).max(0); ax.set_xlim(-lim[0], lim[0]); ax.set_ylim(-lim[1], lim[1])
        if c:
            t = np.deg2rad(r["angle"]); u = np.array([np.cos(t), np.sin(t)]); v = np.array([-u[1], u[0]])
            e = (u * r["offset"])[None] + np.array([-60, 60])[:, None] * v
            ax.plot(*e.T, color="white", lw=1.1, ls=(0, (5, 4)), alpha=.8)
    ax_row[0].set_title(title, color="white", loc="left", fontsize=14)
fig.text(.03, .945, "Does the shape of the skull decide the anatomy of the mind?", color="white", fontsize=23, weight="bold")
fig.text(.03, .905, "Each dot is one of 300 neurons. Orange responds to the left digit, blue to the right digit, grey to both. Dashed line: best straight border. "
         "Columns are the first random seeds, not picked.", color="#aab3c8", fontsize=12.5)
fig.savefig("figures/skulls.png", dpi=110, facecolor=BG)
