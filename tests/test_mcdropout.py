import numpy as np

from unc import mcdropout, mlp


def x(n=20):
    return np.random.default_rng(0).normal(size=(n, 784)).astype(np.float32)


def test_mc_reproducible():
    p = mlp.init(0)
    a = mcdropout.passes(p, x(), 0.3, 4, seed=1)
    b = mcdropout.passes(p, x(), 0.3, 4, seed=1)
    c = mcdropout.passes(p, x(), 0.3, 4, seed=2)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert not np.array_equal(a[0], a[1])  # each pass draws its own masks


def test_mc_t1_shape():
    P = mcdropout.passes(mlp.init(0), x(), 0.3, 1, seed=0)
    assert P.shape == (1, 20, 8) and np.allclose(P.sum(2), 1, atol=1e-5)


def test_mc_rate_zero_equal_passes():
    p = mlp.init(0)
    P = mcdropout.passes(p, x(), 0.0, 3, seed=0)
    assert all(np.array_equal(P[t], mlp.predict_proba(p, x())) for t in range(3))


def test_mc_prefix_stable():
    # the first T passes do not depend on how many passes are asked for (T curve is nested)
    p = mlp.init(0)
    assert np.array_equal(mcdropout.passes(p, x(), 0.3, 2, seed=5),
                          mcdropout.passes(p, x(), 0.3, 6, seed=5)[:2])
