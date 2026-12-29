"""Score round 7."""
import json
import numpy as np
from scipy.stats import wilcoxon
from run7 import ARMS, SEEDS, name

R = {a: [json.load(open(name(*a, k) + ".json")) for k in SEEDS] for a in ARMS}
col = lambda a, k: np.array([r[k] for r in R[a]])
lost = lambda a: 100 * (col(a, "acc") - col(a, "acc_cut"))
split = lambda a: (lost(a) < 2) & (col(a, "small") >= .2)
apart = lambda a: abs(col(a, "right_first") - col(a, "right_last"))  # 10: one image per half
cost = lambda a: col(a, "loss") + col(a, "wire")

if __name__ == "__main__":
    for a in ARMS:
        print(f"{' '.join(a):20s} split {split(a).sum():2d}/12 | accuracy {col(a,'acc').mean():.3f} used {col(a,'used').mean():.2f} "
              f"smaller half {col(a,'small').min():.2f}+ | crossing {col(a,'cross').mean():6.2%} | points lost: median {np.median(lost(a)):.1f}, "
              f"max {lost(a).max():.1f} | grouped {(apart(a) >= 8).sum():2d}/12, d mean {apart(a).mean():.1f} | cost {cost(a).mean():.3f}")
    for a, b in (("one_planted", "one"), ("planted", "digits2")):
        x, y = cost(("narrow", a)), cost(("narrow", b))
        print(f"cost {a} minus {b}: {np.mean(x - y):+.4f}, lower in {(x < y).sum()}/12, p = {wilcoxon(x, y, alternative='less').pvalue:.2g}")
