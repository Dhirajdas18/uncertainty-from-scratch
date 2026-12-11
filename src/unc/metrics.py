"""Scores computed from predicted probabilities P (N, classes)."""

import numpy as np


def accuracy(P: np.ndarray, y: np.ndarray) -> float:
    return float((P.argmax(1) == y).mean())


def share_sure(P: np.ndarray, threshold: float = 0.9) -> float:
    """Share of items whose top answer has probability >= threshold."""
    return float((P.max(1) >= threshold).mean())
