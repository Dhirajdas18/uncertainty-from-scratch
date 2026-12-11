import numpy as np
import torch

from unc import mlp

ATOL = 1e-10


def torch_net(p):
    net = torch.nn.Sequential(
        torch.nn.Linear(784, 256), torch.nn.ReLU(),
        torch.nn.Linear(256, 256), torch.nn.ReLU(),
        torch.nn.Linear(256, 8),
    ).double()
    with torch.no_grad():
        for i, name in zip((0, 2, 4), ("fc1", "fc2", "fc3"), strict=True):
            net[i].weight.copy_(torch.from_numpy(p[f"{name}.W"]))
            net[i].bias.copy_(torch.from_numpy(p[f"{name}.b"]))
    return net


def torch_grads(net):
    return {f"{n}.{w}": getattr(net[i], a).grad.numpy()
            for i, n in zip((0, 2, 4), ("fc1", "fc2", "fc3"), strict=True)
            for w, a in (("W", "weight"), ("b", "bias"))}


def batch(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 784)), rng.integers(0, 8, n)


def test_softmax_xent_matches_torch():
    rng = np.random.default_rng(1)
    logits = np.vstack([rng.normal(size=(4, 8)), rng.normal(size=(2, 8)) * 1e3])
    y = np.array([0, 3, 7, 2, 5, 1])
    loss, d = mlp.softmax_xent(logits, y)
    t = torch.tensor(logits, requires_grad=True)
    tl = torch.nn.functional.cross_entropy(t, torch.tensor(y))
    tl.backward()
    assert np.isfinite(loss) and abs(loss - tl.item()) < ATOL
    assert np.allclose(d, t.grad.numpy(), atol=ATOL, rtol=0)
    assert np.allclose(mlp.softmax(logits), torch.softmax(t, 1).detach().numpy(), atol=ATOL)


def test_loss_grads_match_torch():
    p = mlp.init(0, np.float64)
    x, y = batch(5)
    loss, g = mlp.loss_grads(p, x, y)
    net = torch_net(p)
    tl = torch.nn.functional.cross_entropy(net(torch.from_numpy(x)), torch.from_numpy(y))
    tl.backward()
    assert abs(loss - tl.item()) < ATOL
    for k, v in torch_grads(net).items():
        assert np.allclose(g[k], v, atol=ATOL, rtol=0), k


def test_finite_difference():
    p = mlp.init(3, np.float64)
    x, y = batch(4, seed=3)
    _, g = mlp.loss_grads(p, x, y)
    rng = np.random.default_rng(4)
    h = 1e-6
    for _ in range(20):
        k = mlp.KEYS[rng.integers(len(mlp.KEYS))]
        i = tuple(rng.integers(s) for s in p[k].shape)
        old = p[k][i]
        p[k][i] = old + h
        up = mlp.loss_grads(p, x, y)[0]
        p[k][i] = old - h
        down = mlp.loss_grads(p, x, y)[0]
        p[k][i] = old
        num = (up - down) / (2 * h)
        assert abs(num - g[k][i]) <= 1e-6 * max(1.0, abs(num)), (k, i)


def test_adam_three_steps_match_torch():
    p = mlp.init(5, np.float64)
    net = torch_net(p)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
    state = mlp.adam_init(p)
    for step, n in enumerate((128, 128, 120)):
        x, y = batch(n, seed=10 + step)
        _, g = mlp.loss_grads(p, x, y)
        p, state = mlp.adam_step(p, g, state)
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(torch.from_numpy(x)), torch.from_numpy(y)).backward()
        opt.step()
    for i, n in zip((0, 2, 4), ("fc1", "fc2", "fc3"), strict=True):
        assert np.allclose(p[f"{n}.W"], net[i].weight.detach().numpy(), atol=ATOL, rtol=0)
        assert np.allclose(p[f"{n}.b"], net[i].bias.detach().numpy(), atol=ATOL, rtol=0)


def test_init_matches_torch_bounds():
    p = mlp.init(0)
    for n, (out, inp) in mlp.SIZES.items():
        assert p[f"{n}.W"].shape == (out, inp) and p[f"{n}.b"].shape == (out,)
        assert np.abs(p[f"{n}.W"]).max() <= 1 / np.sqrt(inp)
        assert p[f"{n}.W"].dtype == np.float32
    assert not np.array_equal(p["fc1.W"], mlp.init(1)["fc1.W"])


def test_float32_close():
    x, _ = batch(16)
    a = mlp.forward(mlp.init(0, np.float64), x)
    b = mlp.forward(mlp.init(0), x.astype(np.float32))
    assert b.dtype == np.float32 and np.allclose(a, b, atol=1e-4, rtol=0)
    assert np.allclose(mlp.predict_proba(mlp.init(0), x.astype(np.float32)).sum(1), 1, atol=1e-5)


def test_rate_zero_is_plain():
    p = mlp.init(0, np.float64)
    x, y = batch(6)
    m = mlp.dropout_masks(np.random.default_rng(0), 6, 0.0, np.float64)
    assert all((mm == 1).all() for mm in m)
    assert np.array_equal(mlp.forward(p, x, m), mlp.forward(p, x))
    l1, g1 = mlp.loss_grads(p, x, y, m)
    l2, g2 = mlp.loss_grads(p, x, y)
    assert l1 == l2 and all(np.array_equal(g1[k], g2[k]) for k in g1)


def test_mask_scale():
    m1, m2 = mlp.dropout_masks(np.random.default_rng(1), 4000, 0.3)
    assert set(np.unique(m1)) <= {0.0, np.float32(1 / 0.7)}
    assert abs(m1.mean() - 1) < 0.01 and abs(m2.mean() - 1) < 0.01
    assert abs((m1 == 0).mean() - 0.3) < 0.01


def test_dropout_grads_match_torch():
    p = mlp.init(2, np.float64)
    x, y = batch(5, seed=7)
    m1, m2 = mlp.dropout_masks(np.random.default_rng(3), 5, 0.4, np.float64)
    loss, g = mlp.loss_grads(p, x, y, (m1, m2))
    net = torch_net(p)
    h = torch.relu(net[0](torch.from_numpy(x))) * torch.from_numpy(m1)
    h = torch.relu(net[2](h)) * torch.from_numpy(m2)
    tl = torch.nn.functional.cross_entropy(net[4](h), torch.from_numpy(y))
    tl.backward()
    assert abs(loss - tl.item()) < ATOL
    for k, v in torch_grads(net).items():
        assert np.allclose(g[k], v, atol=ATOL, rtol=0), k
