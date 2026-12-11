import numpy as np
import pytest

from unc import ensemble


def nets(m, n=40, k=8, seed=0):
    return np.random.default_rng(seed).dirichlet(np.ones(k) * 0.5, (m, n))


def test_average_rows_sum_to_one():
    Ps = nets(5)
    P = ensemble.average(Ps)
    assert P.shape == (40, 8) and np.allclose(P.sum(1), 1) and np.allclose(P, Ps.mean(0))


def test_single_net_no_disagreement():
    from unc import metrics
    Ps = nets(1)
    d = ensemble.decompose(Ps)
    assert (d["disagreement"] == 0).all()
    assert np.allclose(d["total"], metrics.entropy(Ps[0]))


def test_disagreement_nonnegative():
    for seed in range(5):
        d = ensemble.decompose(nets(5, seed=seed))
        assert (d["disagreement"] >= 0).all()
        assert np.allclose(d["total"], d["expected"] + d["disagreement"])


def test_identical_nets():
    Ps = np.repeat(nets(1), 5, axis=0)
    d = ensemble.decompose(Ps)
    assert np.allclose(d["disagreement"], 0) and (d["expected"] > 0).all()


def test_disagreement_two_confident_nets():
    Ps = np.array([[[1.0, 0, 0]], [[0, 1.0, 0]]])
    d = ensemble.decompose(Ps)
    assert np.isclose(d["total"][0], np.log(2))
    assert d["expected"][0] == 0 and np.isclose(d["disagreement"][0], np.log(2))


def test_negative_disagreement_beyond_rounding_raises(monkeypatch):
    from unc import metrics
    # total entropy 0 but each net 1: a real negative, not rounding
    calls = iter([np.zeros(40), np.ones(40), np.ones(40)])
    monkeypatch.setattr(metrics, "entropy", lambda P: next(calls))
    with pytest.raises(ValueError):
        ensemble.decompose(nets(2))


def test_size_groups_disjoint():
    for k in range(1, 11):
        g = ensemble.groups(25, k)
        flat = [s for grp in g for s in grp]
        assert len(g) == 25 // k and all(len(x) == k for x in g)
        assert len(flat) == len(set(flat)) and max(flat) < 25
    assert ensemble.groups(25, 5) == [(0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (10, 11, 12, 13, 14),
                                      (15, 16, 17, 18, 19), (20, 21, 22, 23, 24)]


def test_float32_nets_that_agree():
    # confident float32 nets that agree: averaging in float32 must not make disagreement < 0
    from unc import data, mlp, train
    X = data.splits()["test_seen"][0]
    for g in ensemble.groups(25, 3)[:2]:  # dividing by 3 rounds in float32
        Ps = np.stack([mlp.predict_proba(train.get(s), X) for s in g])
        assert Ps.dtype == np.float32
        assert (ensemble.decompose(Ps)["disagreement"] >= 0).all()
