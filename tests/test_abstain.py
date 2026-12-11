import numpy as np

from unc import abstain


def test_hand_example():
    H_val = np.arange(20, dtype=float)  # 95th percentile, linear: 18.05
    tau = abstain.threshold(H_val)
    assert abs(tau - 18.05) < 1e-12
    Hs = np.array([1.0, 5.0, 18.0, 19.0])
    right = np.array([True, False, True, False])
    Hu = np.array([2.0, 18.5, 30.0])
    r = abstain.scores(Hs, right, Hu, tau)
    assert r == {"coverage": 0.75, "risk": 1 / 3, "wrong_answered": 0.25, "caught": 2 / 3}


def test_threshold_ties_answered():
    r = abstain.scores(np.array([1.0, 2.0]), np.array([True, True]), np.array([2.0, 2.5]), 2.0)
    assert r["coverage"] == 1.0 and r["caught"] == 0.5


def test_val_coverage_95():
    H_val = np.random.default_rng(1).gamma(2, size=5000)
    tau = abstain.threshold(H_val)
    assert (H_val <= tau).mean() >= 0.95


def test_curve_endpoints():
    rng = np.random.default_rng(2)
    Hs, right, Hu = rng.random(50), rng.random(50) < 0.8, rng.random(20) + 0.5
    c = abstain.curve(Hs, right, Hu)
    assert np.allclose(np.diff(c["coverage"]), 1 / 50) and c["coverage"][-1] == 1
    assert abs(c["risk"][-1] - (1 - right.mean())) < 1e-12
    k = 30  # each point equals scores() at that item's entropy
    tau = np.sort(Hs)[k - 1]
    r = abstain.scores(Hs, right, Hu, tau)
    assert abs(c["risk"][k - 1] - r["risk"]) < 1e-12
    assert abs(c["caught"][k - 1] - r["caught"]) < 1e-12
