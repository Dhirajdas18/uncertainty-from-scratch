import numpy as np

from unc import metrics


def test_share_sure_boundary():
    P = np.array([[0.9, 0.1], [0.89, 0.11], [0.5, 0.5], [0.05, 0.95]])
    assert metrics.share_sure(P) == 0.5  # 0.9 counts as "90% sure"
    assert metrics.share_sure(P, threshold=0.95) == 0.25


def test_accuracy():
    P = np.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]])
    assert metrics.accuracy(P, np.array([0, 1, 1])) == 2 / 3


def test_entropy_matches_scipy():
    from scipy.stats import entropy
    P = np.random.default_rng(0).dirichlet(np.ones(8), 50)
    assert np.allclose(metrics.entropy(P), entropy(P, axis=1), atol=1e-12, rtol=0)


def test_entropy_zero_probs():
    P = np.array([[1.0, 0, 0], [0.5, 0.5, 0]], dtype=np.float32)
    H = metrics.entropy(P)
    assert np.isfinite(H).all() and np.allclose(H, [0, np.log(2)])


def test_entropy_bounds():
    assert metrics.entropy(np.eye(8))[0] == 0
    assert np.isclose(metrics.entropy(np.full((1, 8), 1 / 8))[0], np.log(8))


def _sk(pos, neg):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def test_auroc_matches_sklearn():
    rng = np.random.default_rng(1)
    pos, neg = rng.normal(1, 1, 300), rng.normal(0, 1, 700)
    assert abs(metrics.auroc(pos, neg) - _sk(pos, neg)) < 1e-12


def test_auroc_ties_match_sklearn():
    rng = np.random.default_rng(2)
    pos, neg = rng.normal(0.5, 1, 200).round(1), rng.normal(0, 1, 500).round(1)
    assert abs(metrics.auroc(pos, neg) - _sk(pos, neg)) < 1e-12
    # by hand, pair by pair: 1.5 + 2.5 + 2.5 wins out of 12 pairs
    assert metrics.auroc(np.array([1.0, 2.0, 2.0]), np.array([0.0, 1.0, 2.0, 3.0])) == 6.5 / 12


def test_auroc_direction():
    assert metrics.auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 0.0
    assert metrics.auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0


def test_auroc_constant():
    assert metrics.auroc(np.ones(5), np.ones(9)) == 0.5


def test_roc_curve_matches_sklearn():
    from sklearn.metrics import roc_curve
    rng = np.random.default_rng(3)
    pos, neg = rng.normal(1, 1, 50).round(1), rng.normal(0, 1, 80).round(1)
    fpr, tpr = metrics.roc_curve(pos, neg)
    f, t, _ = roc_curve(np.r_[np.ones(50), np.zeros(80)], np.r_[pos, neg], drop_intermediate=False)
    assert np.allclose(fpr, f) and np.allclose(tpr, t)
    assert np.isclose(np.trapezoid(tpr, fpr), metrics.auroc(pos, neg))


def test_log_loss():
    from sklearn.metrics import log_loss
    P = np.random.default_rng(4).dirichlet(np.ones(8), 30)
    y = np.random.default_rng(5).integers(0, 8, 30)
    assert abs(metrics.log_loss(P, y) - log_loss(y, P, labels=range(8))) < 1e-12
    assert np.isfinite(metrics.log_loss(np.eye(8)[[1]], np.array([0])))
