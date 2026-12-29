"""Score round 6 and draw its figure."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run6 import ARMS, SEEDS, SMALL, name

col = lambda rs, k: np.array([r[k] for r in rs])
lost = lambda rs: 100 * (col(rs, "acc") - col(rs, "acc_cut"))
split = lambda rs: (lost(rs) < 2) & (col(rs, "small") >= .2)
one_room = lambda rs: col(rs, "small") < .2
R = {a: [json.load(open(name(*a, k) + ".json")) for k in SEEDS] for a in ARMS}

for a, rs in R.items():
    print(f"{' '.join(map(str, a)):20s} split {split(rs).sum():2d}/12 | one room {one_room(rs).sum():2d}/12 (smaller half {np.median(col(rs,'small')):.2f}) | "
          f"accuracy {col(rs,'acc').mean():.3f} used {col(rs,'used').mean():.2f} | crossing {col(rs,'cross').mean():6.2%} | "
          f"points lost: median {np.median(lost(rs)):.1f}, range {lost(rs).min():.1f} to {lost(rs).max():.1f}")

BG, OR, BL, GR = "#0b0e17", "#ff8a3d", "#35c9ff", "#aab3c8"
fig = plt.figure(figsize=(18, 9.4), facecolor=BG)
gs = fig.add_gridspec(2, 4, height_ratios=[.42, 1], left=.05, right=.98, top=.83, bottom=.08, hspace=.3, wspace=.2)
TOP = [("fit", 100, "100 neurons, small container"), ("holes", 100, "100 neurons, big container, fixed gaps"),
       ("roam", 100, "100 neurons, big container, free to move"), ("squeezed", 100, "300 neurons, small container")]
for j, (kind, n, title) in enumerate(TOP):  # first seed, drawn with its wires, all at the same scale
    ax = fig.add_subplot(gs[0, j]); ax.set_facecolor(BG); ax.axis("off"); ax.set_aspect("equal")
    z = np.load(name("narrow", kind, n, SEEDS[0]) + ".npz"); p = z["pos"]
    q = json.load(open(name("narrow", kind, n, SEEDS[0]) + ".json"))
    for a, b in np.argwhere(np.vstack([np.abs(z["W"]), np.abs(z["V"])]) > .03):
        x = (p[a, 0] > 0) != (p[b, 0] > 0)
        ax.plot(*p[[a, b]].T, color=OR if x else BL, lw=1.6 if x else .6, alpha=.95 if x else .45, zorder=3 if x else 1)
    ax.scatter(*p[:-20].T, s=8, color="white", lw=0, zorder=4)
    ax.scatter(*p[-20:].T, s=24, marker="D", color="white", ec=BG, lw=.6, zorder=5)
    ax.set_xlim(-20, 20); ax.set_ylim(-7.5, 7.5)
    ax.set_title(f"{title}\ncutting costs {max(0, 100 * (q['acc'] - q['acc_cut'])):.0f} points", color="white", fontsize=11.5)
ax = fig.add_subplot(gs[1, :]); ax.set_facecolor(BG)
ticks = []
for x0, a in enumerate([("narrow", "fit", 300)] + [("narrow", k, n) for k in ("fit", "holes", "roam", "squeezed") for n in SMALL]):
    rs = R[a]; x = x0 + (0 if x0 == 0 else .7 * ((x0 - 1) // 3 + 1))
    alone = one_room(rs)
    jit = np.linspace(-.25, .25, 12)
    ax.scatter((x + jit)[~alone], lost(rs)[~alone], s=34, color=BL, lw=0, alpha=.85)
    ax.scatter((x + jit)[alone], lost(rs)[alone], s=34, facecolor="none", ec=OR, lw=1.4)
    ax.plot([x - .32, x + .32], [np.median(lost(rs))] * 2, color="white", lw=2)
    ax.text(x, 84, f"{split(rs).sum()}/12", color="white", ha="center", fontsize=13, weight="bold")
    ticks.append((x, a[2] if a[1] != "squeezed" else f"as for {a[2]}"))
for i, t in enumerate(["own container", "big container, fixed gaps", "big container, free to move", "300 neurons, squeezed"]):
    ax.text(ticks[2 + 3 * i][0], 92, t, color=GR, ha="center", fontsize=12.5)
ax.text(-.45, 84, "split:", color=GR, ha="right", fontsize=12.5)
ax.scatter([], [], s=34, color=BL, label="both rooms in use"); ax.scatter([], [], s=34, facecolor="none", ec=OR, label="gathered in one room")
ax.legend(frameon=False, labelcolor="white", fontsize=12, loc="upper left", bbox_to_anchor=(0, .86))
ax.axhline(2, color=GR, lw=1, ls=(0, (4, 4)))
ax.set_xticks(*zip(*ticks)); ax.tick_params(colors=GR, labelsize=11.5); ax.set_ylim(-4, 98); ax.set_yticks(range(0, 81, 20)); ax.set_xlim(-1, ticks[-1][0] + .6)
for q in ax.spines.values(): q.set_visible(False)
ax.grid(axis="y", color="#1d2438"); ax.set_axisbelow(True)
ax.set_xlabel("neurons", color=GR, fontsize=12); ax.set_ylabel("accuracy points lost by cutting", color=GR, fontsize=12)
fig.text(.05, .94, "Is it the number of neurons, or the size of the container?", color="white", fontsize=23, weight="bold")
fig.text(.05, .895, "Top: orange wires cross the middle (first random seed, not picked). Bottom: one dot per network, white bar is the median, "
         "dashed line is the limit for 'split'.", color=GR, fontsize=12.5)
fig.savefig("figures/skulls_round6.png", dpi=110, facecolor=BG)
