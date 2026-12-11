import numpy as np
import torch

from unc import mlp, temperature


def logits(n=2000, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 8)) * 2
    y = np.array([rng.choice(8, p=p) for p in mlp.softmax(z)])  # labels drawn from softmax(z)
    return z * scale, y


def test_scale_t1_identity():
    z, _ = logits(50)
    assert np.array_equal(temperature.scale(z, 1.0), mlp.softmax(z))


def test_scale_keeps_argmax():
    z, _ = logits(500)
    for T in (0.3, 2.5):
        assert np.array_equal(temperature.scale(z, T).argmax(1), z.argmax(1))


def test_fit_calibrated_is_one():
    z, y = logits(20_000)
    assert abs(temperature.fit(z, y) - 1) < 0.05


def test_fit_overconfident_gt1():
    z, y = logits(20_000, scale=3.0)
    assert abs(temperature.fit(z, y) - 3) < 0.15


def test_fit_matches_torch():
    z, y = logits(3000, seed=4, scale=2.2)
    zt, yt = torch.from_numpy(z), torch.from_numpy(y)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=1, max_iter=200, tolerance_grad=1e-12,
                            tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(zt / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    assert abs(temperature.fit(z, y) / log_t.exp().item() - 1) < 1e-5


def test_ens_logits():
    Ps = np.array([[[0.5, 0.5]], [[0.9, 0.1]]])
    assert np.allclose(temperature.ens_logits(Ps), np.log([[0.7, 0.3]]))
    assert np.allclose(mlp.softmax(temperature.ens_logits(Ps)), [[0.7, 0.3]])


def test_fit_constant_logits_returns_one_not_nan():
    # every logit equal: no T changes the probabilities, so curvature is 0
    assert temperature.fit(np.zeros((4, 8)), np.array([0, 1, 2, 3])) == 1.0
