"""Temperature scaling: divide the logits by one number T, fitted on seen validation.

T > 1 softens every answer (less sure), T < 1 sharpens it. The top class never changes, so
accuracy stays the same; only how sure the network says it is moves.
"""

import numpy as np

from unc import mlp


def scale(logits: np.ndarray, T: float) -> np.ndarray:
    return mlp.softmax(logits / T)


def ens_logits(Ps: np.ndarray) -> np.ndarray:
    """Logits for an ensemble: log of the averaged probabilities (softmax gives p̄ back)."""
    return np.log(np.clip(np.mean(Ps, axis=0, dtype=np.float64), 1e-12, None))


def fit(logits: np.ndarray, y: np.ndarray) -> float:
    """T minimising mean log loss, by Newton's method on b = 1/T (log loss is convex in b).

    For softmax(b z): d loss / d b = mean(E_p[z] - z_y), d² loss / d b² = mean(Var_p[z]) >= 0.
    """
    z = np.asarray(logits, np.float64)
    zy = z[np.arange(len(y)), y]
    b = 1.0
    for _ in range(50):
        p = mlp.softmax(b * z)
        ez = (p * z).sum(1)
        grad = (ez - zy).mean()
        curv = ((p * z * z).sum(1) - ez ** 2).mean()
        if curv <= 0:  # every row's logits equal: T changes nothing
            break
        step = grad / curv
        b = max(b - step, b / 10)  # never jump to b <= 0
        if abs(step) < 1e-10:
            break
    return float(1 / b)
