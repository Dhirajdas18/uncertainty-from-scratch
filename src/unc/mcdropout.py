"""Monte Carlo dropout: keep dropout on at test time and average T passes of one network.

Each pass switches off a different random set of units, so one network gives T slightly
different answers: a cheap stand-in for an ensemble (one training run instead of T).
"""

import numpy as np

from unc import mlp


def passes(p: dict, X: np.ndarray, rate: float, T: int, seed: int) -> np.ndarray:
    """(T, N, 8) probabilities; masks from default_rng(10_000 + seed), one draw per pass."""
    rng = np.random.default_rng(10_000 + seed)
    return np.stack([mlp.predict_proba(p, X, mlp.dropout_masks(rng, len(X), rate))
                     for _ in range(T)])
