import numpy as np

from unc import metrics


def test_share_sure_boundary():
    P = np.array([[0.9, 0.1], [0.89, 0.11], [0.5, 0.5], [0.05, 0.95]])
    assert metrics.share_sure(P) == 0.5  # 0.9 counts as "90% sure"
    assert metrics.share_sure(P, threshold=0.95) == 0.25


def test_accuracy():
    P = np.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]])
    assert metrics.accuracy(P, np.array([0, 1, 1])) == 2 / 3
