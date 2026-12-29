"""Draw the round 7 figure."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze7 import SEEDS, apart, col, lost, name, split

BG, OR, BL, GR = "#0b0e17", "#ff8a3d", "#35c9ff", "#aab3c8"
fig = plt.figure(figsize=(18, 10), facecolor=BG)
gs = fig.add_gridspec(2, 4, height_ratios=[.5, 1], left=.05, right=.98, top=.82, bottom=.08, hspace=.32, wspace=.12)
for j, (kind, title) in enumerate((("digits2", "Neurons see both digits, random start"), ("one", "Neurons see one digit, random start"),
                                   ("planted", "Neurons see both digits, outputs start sorted"), ("one_planted", "Neurons see one digit, all start sorted"))):
    ax = fig.add_subplot(gs[0, j]); ax.set_facecolor(BG); ax.axis("off"); ax.set_aspect("equal")
    p = np.load(name("narrow", kind, SEEDS[0]) + ".npz")["pos"]
    ax.scatter(*p[:300].T, s=5, color="#3a4562", lw=0)
    ax.scatter(*p[300:310].T, s=70, color=OR, ec=BG, lw=.8, zorder=3)
    ax.scatter(*p[310:].T, s=70, color=BL, marker="s", ec=BG, lw=.8, zorder=3)
    ax.set_title(f"{title}\none digit per half: {(apart(('narrow', kind)) >= 8).sum()} of 12 networks", color="white", fontsize=12)

def panel(spec, arms, title, ylabel=""):
    ax = fig.add_subplot(spec); ax.set_facecolor(BG)
    for x, (a, _) in enumerate(arms):
        c = OR if a[0] == "strip" else BL
        ax.scatter(x + np.linspace(-.22, .22, 12), lost(a), s=32, color=c, lw=0, alpha=.85)
        ax.plot([x - .28, x + .28], [np.median(lost(a))] * 2, color="white", lw=2)
        ax.text(x, 78, f"{split(a).sum()}/12", color="white", ha="center", fontsize=13, weight="bold")
    ax.axhline(2, color=GR, lw=1, ls=(0, (4, 4)))
    ax.set_xticks(range(len(arms)), [t for _, t in arms]); ax.tick_params(colors=GR, labelsize=11.5)
    ax.set_ylim(-3, 84); ax.set_yticks(range(0, 71, 10)); ax.set_xlim(-.6, len(arms) - .4)
    for q in ax.spines.values(): q.set_visible(False)
    ax.grid(axis="y", color="#1d2438"); ax.set_axisbelow(True)
    ax.set_title(title, color="white", fontsize=14, loc="left"); ax.set_ylabel(ylabel, color=GR, fontsize=12)

N = lambda k: ("narrow", k)
panel(gs[1, :2], [(N("digits2"), "2 digits"), (N("digits3"), "3 digits"), (N("digits4"), "4 digits"), (N("digits4_600"), "4 digits,\n600 neurons")],
      "More work for the same 300 neurons", "accuracy points lost by cutting")
panel(gs[1, 2:], [(N("letters"), "letters"), (N("unequal"), "clear +\nnoisy digit"), (("strip", "digits2"), "strip,\n2 digits"),
                  (("strip", "digits4"), "strip,\n4 digits"), (("strip", "letters"), "strip,\nletters"), (("strip", "unequal"), "strip, clear +\nnoisy digit")],
      "Other tasks, with a neck (blue) and without (orange)")
fig.text(.05, .935, "What decides who does what?", color="white", fontsize=23, weight="bold")
fig.text(.05, .88, "Top: where the 20 answers end up (circles: left digit, squares: right digit; first random seed, not picked). Bottom: one dot per network,\n"
         "white bar is the median, numbers count the networks that split, dashed line is the limit for 'split'.", color=GR, fontsize=12.5)
fig.savefig("figures/skulls_round7.png", dpi=110, facecolor=BG)
