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
    a, _, b, _ = sk.load(split="calibrate7")
    c, _, f, _ = sk.load(split="fresh")
    assert not ids(f) & (ids(a) | ids(b) | ids(c) | ids(d) | ids(old)) and len(f) == 400


def test_empty_places_change_nothing_unless_asked():
    a = sk.train("narrow", 5, 0.06, n=40, iters=200, hot=0.3, tries=300, readout=0.06)
    b = sk.train("narrow", 5, 0.06, n=40, iters=200, hot=0.3, tries=300, readout=0.06, room=60, roam=True)
    assert a[1].shape == b[1].shape == (60, 2) and np.array_equal(a[1], b[1])
    assert np.array_equal(a[0].p["W"], b[0].p["W"])


def test_fixed_holes_stay_empty_and_roaming_neurons_huddle():
    kw = dict(n=40, iters=400, hot=0.3, tries=800, readout=0.06)
    lattice = sk.container("narrow", 200, np.random.default_rng(5))
    start = sk.train("narrow", 5, 0.06, room=200, swaps=False, **kw)[1]
    fixed = sk.train("narrow", 5, 0.06, room=200, **kw)[1]
    roam = sk.train("narrow", 5, 0.06, room=200, roam=True, **kw)[1]
    order = lambda p: p[np.lexsort(p.T)]
    assert np.allclose(order(fixed), order(start)) and not np.allclose(order(roam), order(start))
    for p in (fixed, roam):  # one unit per place, and only real places
        near = np.sqrt(((p[:, None] - lattice[None]) ** 2).sum(-1))
        assert np.allclose(near.min(1), 0) and len(set(near.argmin(1))) == 60
    assert sk.distances(roam).mean() < 0.8 * sk.distances(fixed).mean()


def test_scaling_the_container_is_the_same_as_scaling_the_price():
    kw = dict(n=40, iters=200, hot=0.3, tries=300)
    a = sk.train("narrow", 5, 0.06, readout=0.06, scale=0.5, **kw)
    b = sk.train("narrow", 5, 0.03, readout=0.03, **kw)
    assert np.allclose(a[1], b[1] * 0.5) and np.allclose(a[0].p["W"], b[0].p["W"], atol=1e-3)


def test_gradients_with_four_images():
    rng = np.random.default_rng(0)
    net = sk.Sheet(20, rng, dtype=np.float64, tasks=4, n_in=256)
    x, ys = rng.normal(size=(12, 256)), rng.integers(0, 10, (4, 12))
    _, g = net.loss_grad(x, *ys)
    assert net.p["V"].shape == (40, 20)
    for k, P in net.p.items():
        idx = np.argwhere(np.abs(g[k]) > 1e-6)
        for i in map(tuple, rng.permutation(idx)[:15]):
            old = P[i]
            P[i] = old + 1e-6; up = net.loss_grad(x, *ys)[0]
            P[i] = old - 1e-6; down = net.loss_grad(x, *ys)[0]
            P[i] = old
            assert np.isclose((up - down) / 2e-6, g[k][i], rtol=1e-4, atol=1e-8), (k, i)


def test_noise_only_touches_the_last_image():
    X, y = sk.load()[:2]
    a = sk.pairs(X, y, 50, np.random.default_rng(1))
    b = sk.pairs(X, y, 50, np.random.default_rng(1), noise=0.5)
    assert np.array_equal(a[0][:, :64], b[0][:, :64]) and abs((b[0] - a[0])[:, 64:].std() - 0.5) < 0.03
    assert np.array_equal(a[2], b[2])


@pytest.mark.parametrize("neurons", [False, True])
def test_planting_sorts_by_image_and_keeps_places(neurons):
    pos = sk.container("narrow", 320, np.random.default_rng(4))[np.random.default_rng(0).permutation(320)]
    q = sk.plant_by_image(pos, 300, neurons)
    order = lambda p: p[np.lexsort(p.T)]
    assert np.array_equal(order(pos), order(q))
    assert (q[300:310, 0] <= 0).all() and (q[310:, 0] > 0).all()
    if neurons:
        assert ((q[:300, 0] > 0) == np.arange(300) % 2).mean() > 0.95


def test_letters_are_repeatable_and_learnable():
    from letters import letters
    a, ya, b, yb = letters(700, 200)
    assert np.array_equal(a, letters(700, 200)[0]) and a.shape == (500, 256)
    near = ya[((b[:, None] - a[None]) ** 2).sum(-1).argmin(1)]
    assert (near == yb).mean() > 0.5
