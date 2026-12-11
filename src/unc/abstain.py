"""Saying "I don't know": answer only when the entropy is at or below a threshold.

The threshold comes from seen validation pictures only (the never-seen classes play no part):
the 95th percentile of their entropy (linear interpolation), so at least 95% of them sit at or
below it when there are many (5,000 here; with very few items the share can fall under 95%).
"""

import numpy as np


def threshold(H_val: np.ndarray, keep: float = 0.95) -> float:
    return float(np.quantile(H_val, keep))


def scores(H_seen: np.ndarray, right_seen: np.ndarray, H_unseen: np.ndarray, tau: float) -> dict:
    """coverage: share of seen answered; risk: wrong among those answered; wrong_answered: wrong
    and answered, as a share of all seen; caught: share of never-seen that get "I don't know"."""
    answered = H_seen <= tau
    wrong = answered & ~right_seen
    return {"coverage": float(answered.mean()),
            "risk": float(wrong.sum() / max(answered.sum(), 1)),
            "wrong_answered": float(wrong.mean()),
            "caught": float((H_unseen > tau).mean())}


def curve(H_seen: np.ndarray, right_seen: np.ndarray, H_unseen: np.ndarray) -> dict:
    """Answer the k least-unsure seen pictures, k = 1..N (threshold at the k-th entropy)."""
    order = np.argsort(H_seen, kind="stable")
    k = np.arange(1, len(H_seen) + 1)
    wrong = np.cumsum(~right_seen[order])
    taus = H_seen[order]
    caught = 1 - np.searchsorted(np.sort(H_unseen), taus, side="right") / len(H_unseen)
    return {"coverage": k / len(H_seen), "risk": wrong / k, "caught": caught}
