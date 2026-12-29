import numpy as np
import pytest
import skull as sk


def test_gradients_match_numerical():
    rng = np.random.default_rng(0)
    net = sk.Sheet(20, rng, dtype=np.float64)
    x, ya, yb = rng.normal(size=(12, 128)), rng.integers(0, 10, 12), rng.integers(0, 10, 12)
    _, g = net.loss_grad(x, ya, yb)
    for k, P in net.p.items():
        idx = np.argwhere(np.abs(g[k]) > 1e-6)
        assert len(idx) > 5
        for i in map(tuple, rng.permutation(idx)[:25]):
            old = P[i]
            P[i] = old + 1e-6
            up = net.loss_grad(x, ya, yb)[0]
            P[i] = old - 1e-6
            down = net.loss_grad(x, ya, yb)[0]
            P[i] = old
            assert np.isclose((up - down) / 2e-6, g[k][i], rtol=1e-4, atol=1e-8), (k, i)


@pytest.mark.parametrize("shape", ["disc", "dumbbell", "strip", "narrow"])
def test_containers_have_equal_area(shape):
    pos = sk.container(shape, 300, np.random.default_rng(3))
    assert pos.shape == (300, 2)
    D = sk.distances(pos) + 99 * np.eye(300)
    assert np.isclose(D.min(), 1)


def test_swap_gains_are_real_and_keep_positions():
    rng = np.random.default_rng(0)
    pos = sk.container("disc", 60, rng)
    W = rng.normal(size=(60, 60)) * (rng.random((60, 60)) < 0.1)
    cost = lambda p: (np.abs(W) * sk.distances(p)).sum()
    costs = [cost(pos)] + [cost(sk.swap(W, pos.copy(), k)) for k in (1, 2, 5, 20, 500)]
    assert all(b < a for a, b in zip(costs, costs[1:]))
    q = sk.swap(W, pos.copy(), 500)
    assert np.allclose(np.sort(q[:, 0]), np.sort(pos[:, 0]))
    # finished means finished: no single trade shortens the wiring any more
    base = cost(q)
    for i in range(60):
        for j in range(i):
            r = q.copy(); r[[i, j]] = r[[j, i]]
            assert cost(r) > base - 1e-3


@pytest.mark.parametrize("deg", [0, 45, 120])
def test_best_cut_recovers_planted_border(deg):
    pos = sk.container("disc", 300, np.random.default_rng(1))
    t = np.deg2rad(deg)
    acc, ang, off = sk.best_cut(pos, pos @ [np.cos(t), np.sin(t)] > 0)
    assert acc > 0.98 and min(abs(ang - deg), 180 - abs(ang - deg)) <= 6 and abs(off) < 1


def test_selectivity_on_handmade_neurons():
    net = sk.Sheet(2, np.random.default_rng(0), steps=1)
    U = np.zeros((2, 128)); U[0, 64 + 20] = 1; U[1, 20] = 1
    net.p.update(U=U, W=np.array([[0, 1.], [1, 0]]), b=np.ones((2, 2)))
    s, alive = sk.selectivity(net, sk.load()[2:])
    assert alive.all() and s[0] > 0.99 and s[1] < -0.99


def test_cold_anneal_only_shortens_wiring_and_keeps_positions():
    rng = np.random.default_rng(0)
    pos = sk.container("narrow", 80, rng)
    W = rng.normal(size=(80, 80)) * (rng.random((80, 80)) < 0.1)
    cost = lambda p: (np.abs(W) * sk.distances(p)).sum()
    last = cost(pos)
    for _ in range(5):
        q = sk.anneal(W, pos, 1e-9, 300, rng)
        assert cost(q) < last and np.allclose(np.sort(q[:, 0]), np.sort(pos[:, 0]))
        pos, last = q, cost(q)


def test_anneal_puts_two_planted_modules_in_the_two_bells():
    rng = np.random.default_rng(2)
    pos = sk.container("narrow", 120, rng)[rng.permutation(120)]
    lab = np.arange(120) % 2 == 0
    W = (rng.random((120, 120)) < np.where(lab[:, None] == lab, 0.15, 0.005)) * 1.0
    for t in np.linspace(1, 0, 30) ** 2 * 0.3:
        pos = sk.anneal(W, pos, t, 4000, rng)
    right = pos[:, 0] > 0
    assert max((right == lab).mean(), (right != lab).mean()) > 0.9


def test_one_digit_mask():
    m = sk.Sheet(40, np.random.default_rng(0), one_digit=True).mask
    assert (m.sum(1) == 8).all() and m[::2, 64:].sum() == 0 and m[1::2, :64].sum() == 0


def test_sealed_networks_never_touch():
    rng = np.random.default_rng(0)
    net = sk.Sheet(40, rng, sealed=True)
    Xa, ya, *_ = sk.load()
    for _ in range(20):
        net.step(net.loss_grad(*sk.pairs(Xa, ya, 32, rng))[1], 1e-2)
    side = np.arange(40) % 2
    assert np.abs(net.p["W"][side[:, None] != side]).max() == 0
    x = rng.normal(size=(5, 128)); y = x.copy(); y[:, 64:] = 0
    a, b = net.forward(x)[1], net.forward(y)[1]
    assert np.allclose(a[:, :10], b[:, :10]) and not np.allclose(a[:, 10:], b[:, 10:])


def test_charged_readout_pulls_outputs_to_their_neurons():
    out = {}
    for cost in (0, 0.06):
        net, pos, _ = sk.train("narrow", 5, 0.06, n=80, iters=400, hot=0.3, tries=800, readout=cost)
        assert pos.shape == (100, 2)
        V = np.abs(net.p["V"])
        out[cost] = (V * sk.distances(pos)[80:, :80]).sum() / V.sum()
    assert out[0.06] < 0.6 * out[0]


def test_final_images_are_never_seen_in_calibration():
    ids = lambda X: {x.tobytes() for x in X}
    a, _, b, _ = sk.load(split="calibrate")
    c, _, d, _ = sk.load(split="final")
    old = sk.load()[2]
    assert not ids(d) & (ids(a) | ids(b) | ids(c)) and not ids(d) & ids(old)
    assert (len(a), len(b), len(c), len(d)) == (1000, 397, 1397, 400)
