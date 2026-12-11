"""Several networks vote: average their probabilities, and split the uncertainty in two.

total = H(p̄): how spread out the averaged answer is.
expected = mean of each net's own entropy: "each net is unsure" (the picture itself is ambiguous).
disagreement = total - expected (mutual information): "the nets disagree". It is 0 when the nets
give identical answers and grows when confident nets name different classes.
"""

import numpy as np

from unc import metrics, mlp, train


def average(Ps: np.ndarray) -> np.ndarray:
    """Ps (M nets, N items, K classes) -> p̄ (N, K)."""
    return Ps.mean(0)


def decompose(Ps: np.ndarray) -> dict[str, np.ndarray]:
    Ps = np.asarray(Ps, dtype=np.float64)  # a float32 mean rounds (e.g. /3): total < expected
    total = metrics.entropy(average(Ps))
    expected = np.mean([metrics.entropy(P) for P in Ps], axis=0)
    dis = total - expected
    if (dis < -1e-12).any():  # never below 0 in exact maths (Jensen); allow float rounding only
        raise ValueError(f"disagreement {dis.min()} < 0")
    return {"total": total, "expected": expected, "disagreement": np.maximum(dis, 0.0)}


def groups(n_seeds: int, k: int) -> list[tuple[int, ...]]:
    """Disjoint groups of k consecutive seeds: (0..k-1), (k..2k-1), ..."""
    return [tuple(range(i, i + k)) for i in range(0, n_seeds - k + 1, k)]


def probs(seeds, X: np.ndarray) -> np.ndarray:
    return np.stack([mlp.predict_proba(train.get(s), X) for s in seeds])


