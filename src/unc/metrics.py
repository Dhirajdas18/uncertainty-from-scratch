"""Scores computed from predicted probabilities P (N, classes)."""

import numpy as np


def accuracy(P: np.ndarray, y: np.ndarray) -> float:
    return float((P.argmax(1) == y).mean())


def share_sure(P: np.ndarray, threshold: float = 0.9) -> float:
    """Share of items whose top answer has probability >= threshold."""
    return float((P.max(1) >= threshold).mean())


def entropy(P: np.ndarray) -> np.ndarray:
    """H(p) = -sum_k p_k ln p_k in nats, with 0 ln 0 = 0. 0 = certain; ln(classes) = uniform."""
    P = np.asarray(P, dtype=np.float64)
    logs = np.log(np.where(P > 0, P, 1.0))  # ln 1 = 0 where p = 0
    return -(P * logs).sum(1)


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n, tied values sharing the average of their ranks."""
    order = np.argsort(x, kind="stable")
    s = x[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    ends = np.r_[starts[1:], len(s)]
    avg = (starts + 1 + ends) / 2  # mean of ranks starts+1 .. ends
    ranks = np.empty(len(x))
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


def auroc(score_pos: np.ndarray, score_neg: np.ndarray) -> float:
    """Chance that a random positive scores higher than a random negative (ties count half).

    Rank formula (Mann-Whitney): rank all scores together; AUROC =
    (sum of the positives' ranks - n_pos (n_pos + 1) / 2) / (n_pos n_neg).
    """
    n_pos, n_neg = len(score_pos), len(score_neg)
    r = _ranks(np.r_[score_pos, score_neg].astype(np.float64))
    return float((r[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_curve(score_pos: np.ndarray, score_neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(false positive rate, true positive rate) when flagging every score >= t, for t from
    above the highest score down through each distinct score."""
    t = np.unique(np.r_[score_pos, score_neg])[::-1]
    pos, neg = np.sort(score_pos), np.sort(score_neg)
    tpr = 1 - np.searchsorted(pos, t, side="left") / len(pos)
    fpr = 1 - np.searchsorted(neg, t, side="left") / len(neg)
    return np.r_[0.0, fpr], np.r_[0.0, tpr]


def log_loss(P: np.ndarray, y: np.ndarray) -> float:
    """Mean -ln p(true class); p clipped at 1e-12 so a confident miss costs ~27.6, not infinity."""
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).mean())


def reliability(P: np.ndarray, y: np.ndarray, bins: int = 15) -> dict:
    """Per equal-width bin of top probability: mean confidence, accuracy and count.
    A top probability of exactly 1.0 goes in the last bin; empty bins give NaN."""
    conf, right = P.max(1), (P.argmax(1) == y)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    count = np.bincount(b, minlength=bins)
    with np.errstate(invalid="ignore"):
        mean_conf = np.bincount(b, conf, bins) / count
        acc = np.bincount(b, right, bins) / count
    return {"lo": np.arange(bins) / bins, "conf": mean_conf, "acc": acc, "count": count}


def ece(P: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: share-weighted gap between accuracy and confidence per bin."""
    r = reliability(P, y, bins)
    ok = r["count"] > 0
    return float((r["count"][ok] / len(y) * np.abs(r["acc"][ok] - r["conf"][ok])).sum())
