"""A neural network that lives on a 2D sheet, written in plain NumPy.

Each neuron sees a few random pixels at step 0. After that, signals can only
move through the recurrent weights W, and each weight pays for its length.
"""
import numpy as np
from sklearn.datasets import load_digits


# ---------- containers ----------
NECK = {"dumbbell": 0.3, "narrow": 0.1, "neck50": 0.5, "neck70": 0.7}  # half-width of the neck, bells have radius 1


def inside(shape, p):
    x, y = p[:, 0], p[:, 1]
    if shape == "disc":
        return x**2 + y**2 <= 1
    if shape in NECK:
        bells = np.minimum((x - 1.35) ** 2, (x + 1.35) ** 2) + y**2 <= 1
        return bells | ((np.abs(x) <= 1.35) & (np.abs(y) <= NECK[shape]))
    if shape == "strip":  # same length-to-height ratio as the dumbbell, no neck
        return (np.abs(x) <= 2.35) & (np.abs(y) <= 1)
    raise ValueError(shape)


def container(shape, n, rng):
    """Exactly n unit-spaced lattice points, so every shape has the same area.
    The lattice is turned and shifted at random so it favours no direction."""
    g = np.arange(-40, 41)
    pts = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) + rng.random(2)
    a = rng.random() * np.pi
    pts = pts @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    lo, hi = 1.0, 30.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if inside(shape, pts / mid).sum() >= n:
            hi = mid
        else:
            lo = mid
    pts = pts[inside(shape, pts / hi)]
    return pts[np.sort(rng.permutation(len(pts))[:n])]


def distances(pos):
    return np.sqrt(((pos[:, None] - pos[None]) ** 2).sum(-1))


# ---------- data: two independent digits shown at once ----------
def load(seed=0, split="old"):
    """old: rounds 1 to 4. The other two keep 400 images that no earlier round was ever
    scored on. calibrate: never shows them. final: they are the test set.
    fresh: another 400, always training images until round 7. calibrate7: never shows them."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0 - 0.3).astype(np.float32)
    o = np.random.default_rng(seed).permutation(len(X))
    train, test = {"old": (o[:1400], o[1400:]), "calibrate": (o[:1000], o[1400:]),
                   "final": (np.r_[o[:1000], o[1400:]], o[1000:1400]),
                   "fresh": (np.r_[o[:600], o[1000:]], o[600:1000]),
                   "calibrate7": (np.r_[o[:600], o[1400:]], o[1000:1400])}[split]
    return X[train], y[train], X[test], y[test]


def pairs(X, y, n, rng, k=2, noise=0):
    """k independent images side by side. noise blurs the last one, to make it the hard one."""
    at = rng.integers(0, len(X), (k, n))
    x = np.hstack([X[i] for i in at])
    if noise:
        x[:, -X.shape[1]:] += noise * rng.standard_normal((n, X.shape[1]), dtype=x.dtype)
    return x, *(y[i] for i in at)


# ---------- network ----------
class Sheet:
    def __init__(self, n, rng, steps=3, fan_in=8, n_in=128, dtype=np.float32, one_digit=False, sealed=False,
                 tasks=2, noise=0):
        self.steps, self.tasks, self.noise = steps, tasks, noise
        n_out = 10 * tasks
        self.mask = np.zeros((n, n_in), dtype)
        for i, r in enumerate(self.mask):
            if one_digit or sealed:  # a neuron sees only one of the two images
                r[rng.choice(n_in // 2, fan_in, replace=False) + (i % 2) * n_in // 2] = 1
            else:
                r[rng.choice(n_in, fan_in, replace=False)] = 1
        self.off = (1 - np.eye(n)).astype(dtype)  # no self-connections
        self.read = np.ones((n_out, n), dtype)
        if sealed:  # positive control: two separate networks sharing one container
            side = np.arange(n) % 2
            self.off *= side[:, None] == side
            self.read = ((np.arange(20) >= 10)[:, None] == side).astype(dtype)
        self.p = {
            "U": rng.normal(0, 1 / np.sqrt(fan_in), (n, n_in)) * self.mask * 1.4,
            "W": rng.normal(0, np.sqrt(2 / n), (n, n)) * self.off,
            "b": np.full((steps + 1, n), 0.05),
            "V": rng.normal(0, 1 / np.sqrt(n), (n_out, n)) * self.read,
            "c": np.zeros(n_out),
        }
        self.p = {k: v.astype(dtype) for k, v in self.p.items()}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, x, alive=None):
        p = self.p
        hs = []
        for t in range(self.steps + 1):
            z = (x @ p["U"].T if t == 0 else hs[-1] @ p["W"].T) + p["b"][t]
            h = np.maximum(z, 0)
            hs.append(h if alive is None else h * alive)
        return hs, hs[-1] @ p["V"].T + p["c"]

    def loss_grad(self, x, *ys):
        p, n = self.p, len(x)
        hs, o = self.forward(x)
        loss, d = 0.0, np.empty_like(o)
        for i, y in enumerate(ys):
            s = slice(10 * i, 10 * i + 10)
            q = np.exp(o[:, s] - o[:, s].max(1, keepdims=True))
            q /= q.sum(1, keepdims=True)
            loss -= np.log(q[np.arange(n), y] + 1e-12).mean()
            q[np.arange(n), y] -= 1
            d[:, s] = q / n
        g = {"V": (d.T @ hs[-1]) * self.read, "c": d.sum(0),
             "W": np.zeros_like(p["W"]), "b": np.zeros_like(p["b"])}
        e = d @ p["V"]
        for t in range(self.steps, -1, -1):
            e = e * (hs[t] > 0)
            g["b"][t] = e.sum(0)
            if t:
                g["W"] += e.T @ hs[t - 1]
                e = e @ p["W"]
            else:
                g["U"] = (e.T @ x) * self.mask
        g["W"] *= self.off
        return loss, g

    def step(self, g, lr, shrink=None, shrink_v=None):
        """Adam, then pull each weight toward zero by its wiring cost."""
        self.t += 1
        c1, c2 = 1 - 0.9**self.t, 1 - 0.999**self.t
        for k, P in self.p.items():
            m, v, tmp = self.m[k], self.v[k], g[k].copy()
            m *= 0.9
            m += 0.1 * tmp
            tmp *= tmp
            tmp *= 0.001
            v *= 0.999
            v += tmp
            np.sqrt(v, out=tmp)
            tmp += 1e-8
            np.divide(m, tmp, out=tmp)
            tmp *= lr * c2**0.5 / c1
            P -= tmp
        if shrink is not None:
            W = self.p["W"]
            self.p["W"] = np.sign(W) * np.maximum(np.abs(W) - lr * shrink, 0)
        if shrink_v is not None:
            V = self.p["V"]
            self.p["V"] = np.sign(V) * np.maximum(np.abs(V) - lr * shrink_v, 0)


def swap(W, pos, max_swaps=60):
    """Greedily trade the places of two neurons while that shortens the wiring."""
    S = np.abs(W) + np.abs(W).T
    np.fill_diagonal(S, 0)  # a self-connection has no length wherever it sits
    D = distances(pos).astype(S.dtype)
    C = S @ D
    for _ in range(max_swaps):
        c = np.diag(C)
        gain = c[:, None] + c[None] - C - C.T - 2 * S * D
        np.fill_diagonal(gain, 0)
        i, j = np.unravel_index(gain.argmax(), gain.shape)
        if gain[i, j] < 1e-4:
            break
        C += np.outer(S[:, i] - S[:, j], D[j] - D[i])
        ij, ji = [i, j], [j, i]
        D[:, ij] = D[:, ji]
        D[ij] = D[ji]
        C[:, ij] = C[:, ji]
        pos[ij] = pos[ji]
    return pos


def anneal(W, pos, temp, tries, rng, units=None):
    """Metropolis swapping: a trade that lengthens the wiring by d still happens
    with probability exp(-d / T). T is temp times the average wiring per neuron.
    units: how many rows of W are real, when the rest are empty places."""
    n = len(W)
    S = np.abs(W) + np.abs(W).T
    np.fill_diagonal(S, 0)
    S = S.astype(np.float64)
    D = distances(pos)
    T = temp * (S * D).sum() / (units or n)
    at = np.arange(n)  # at[i] is the place neuron i occupies
    I, J = rng.integers(0, n, (2, tries))
    bar = T * -np.log(rng.random(tries))
    for i, j, b in zip(I.tolist(), J.tolist(), bar.tolist()):
        if i == j:
            continue
        a, c = at[i], at[j]
        rise = (S[i] - S[j]) @ (D[c] - D[a])[at] + 2 * S[i, j] * D[a, c]
        if rise < b:
            at[i], at[j] = c, a
    return pos[at]


def plant_by_image(pos, n, neurons):
    """Trade places until outputs of image 1 sit on the left and those of image 2 on the right."""
    pos = pos.copy()
    want = np.r_[np.arange(n) % 2, np.arange(20) >= 10].astype(bool)  # True: belongs on the right
    fixed = np.arange(n + 20) >= (0 if neurons else n)
    for i in np.flatnonzero(fixed):
        if (pos[i, 0] > 0) != want[i]:
            other = (pos[:, 0] > 0) == want[i]
            free = other & (~fixed | ((pos[:, 0] > 0) != want))
            if free.any():
                j = np.flatnonzero(free)[0]
                pos[[i, j]] = pos[[j, i]]
    return pos


def train(shape, seed, lam, n=300, iters=4000, swaps=True, lr=2e-3, batch=64,
          hot=0, tries=4000, one_digit=False, sealed=False, readout=None, split="old",
          room=None, roam=False, scale=1, tasks=2, noise=0, data=None, fan_in=8, plant=False):
    """readout=None: output units have no place. Otherwise the 20 output units live in
    the container too (the last 20 rows of pos) and their wires cost `readout` per length.
    room: build a container with this many places, more than are needed. roam: neurons may
    move into the empty places. Otherwise the empty places are fixed holes, picked at random.
    scale: stretch or squeeze the container without changing how many places it has.
    tasks: how many images at once, with 10 outputs each. data: other images than the digits.
    plant: start with the outputs, and with one_digit the neurons, sorted by image into the two halves."""
    rng = np.random.default_rng(seed)
    units = n if readout is None else n + 10 * tasks
    room = room or units
    places = room if roam else units  # rows of pos: neurons, outputs, then empty places
    Xtr, ytr, Xte, yte = data or load(split=split)
    pos = container(shape, room, rng)[rng.permutation(room)[:places]] * scale
    net = Sheet(n, rng, one_digit=one_digit, sealed=sealed, tasks=tasks, noise=noise, fan_in=fan_in,
                n_in=tasks * Xtr.shape[1])
    if plant:
        pos = plant_by_image(pos, n, one_digit)
    D = distances(pos).astype(np.float32)
    for it in range(iters):
        _, g = net.loss_grad(*pairs(Xtr, ytr, batch, rng, tasks, noise))
        rate = lr * (1 if it < iters * 0.7 else 0.25)
        net.step(g, rate, lam * D[:n, :n] if lam else None, readout * D[n:units, :n] if readout else None)
        if swaps and it % 40 == 39:
            wires = net.p["W"]
            if places > n:
                wires = np.zeros((places, places), np.float32)
                wires[:n, :n] = net.p["W"]
                if readout:
                    wires[n:units, :n] = net.p["V"] * (readout / lam)
            cool = 1 - it / (iters * 0.7)  # cold for the last 30% of training
            if hot and cool > 0:
                pos = anneal(wires, pos, hot * cool**2, tries, rng, units)
            else:
                pos = swap(wires, pos)
            D = distances(pos).astype(np.float32)
    return net, pos[:units], (Xte, yte)


# ---------- measurements ----------
def accuracy(net, test, alive=None):
    x, *ys = pairs(*test, 4000, np.random.default_rng(1), net.tasks, net.noise)
    o = net.forward(x, alive)[1]
    return tuple((o[:, 10 * i:10 * i + 10].argmax(1) == y).mean() for i, y in enumerate(ys))


def selectivity(net, test, k=40):
    """+1: a neuron responds only to the left digit, -1: only to the right one.
    Show every left x right combination and split each neuron's variance."""
    X = test[0]
    x = np.hstack([np.repeat(X[:k], k, 0), np.tile(X[k:2 * k], (k, 1))])
    va = vb = 0
    for h in net.forward(x)[0][1:]:
        h = h.reshape(k, k, -1)
        va, vb = va + h.mean(1).var(0), vb + h.mean(0).var(0)
    alive = va + vb > 1e-6
    return np.where(alive, (va - vb) / np.maximum(va + vb, 1e-12), 0), alive


ANGLES = np.arange(0, 180, 3)


def best_cut(pos, lab):
    """Best straight border between the two groups, as balanced accuracy.
    Angle is the direction across the border: 0 means it cuts the long axis."""
    th = np.deg2rad(ANGLES)
    proj = pos @ np.stack([np.cos(th), np.sin(th)])
    o = proj.argsort(0)
    L = lab[o]
    acc = 0.5 + 0.5 * np.abs(np.cumsum(L, 0) / max(L[:, 0].sum(), 1)
                             - np.cumsum(~L, 0) / max((~L[:, 0]).sum(), 1))
    i, j = np.unravel_index(acc.argmax(), acc.shape)
    nxt = min(i + 1, len(o) - 1)
    offset = (proj[o[i, j], j] + proj[o[nxt, j], j]) / 2
    return acc[i, j], ANGLES[j], offset


def neighbour_agreement(pos, lab, k=6):
    nn = distances(pos).argsort(1)[:, 1:k + 1]
    return (lab[nn] == lab[:, None]).mean()


def measure(net, pos, test, seed=0, perms=100):
    s, alive = selectivity(net, test)
    P, lab = pos[alive], s[alive] > 0
    rng = np.random.default_rng(seed)
    cut, angle, offset = best_cut(P, lab)
    null = [best_cut(P, rng.permutation(lab))[0] for _ in range(perms)]
    a, b = accuracy(net, test)
    noA = accuracy(net, test, ~(alive & (s > 0)))
    noB = accuracy(net, test, ~(alive & (s <= 0)))
    W = np.abs(net.p["W"])
    return dict(accA=a, accB=b, alive=int(alive.sum()), shareA=lab.mean(),
                pure=(np.abs(s[alive]) > 0.8).mean(), cut=cut,
                cut_null95=np.quantile(null, 0.95), angle=int(angle), offset=offset,
                neigh=neighbour_agreement(P, lab),
                mean_len=(W * distances(pos)).sum() / W.sum(),
                wires=(W > 1e-3).mean(),
                lesA_A=noA[0], lesA_B=noA[1], lesB_A=noB[0], lesB_B=noB[1]), s, alive
