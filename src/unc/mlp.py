"""The network, in NumPy: dense 784 -> 256, ReLU -> dense 256 -> 256, ReLU -> dense 256 -> 8.

Weights are stored like PyTorch's nn.Linear: W shaped (out, in), so a layer is x @ W.T + b.
"""

import numpy as np

SIZES = {"fc1": (256, 784), "fc2": (256, 256), "fc3": (8, 256)}
KEYS = tuple(f"{n}.{w}" for n in SIZES for w in ("W", "b"))


def init(seed: int, dtype=np.float32) -> dict:
    """PyTorch's nn.Linear default: weights and biases uniform in +-1/sqrt(fan_in)."""
    rng = np.random.default_rng(seed)
    p = {}
    for n, (out, inp) in SIZES.items():
        bound = 1 / np.sqrt(inp)
        p[f"{n}.W"] = rng.uniform(-bound, bound, (out, inp)).astype(dtype)
        p[f"{n}.b"] = rng.uniform(-bound, bound, out).astype(dtype)
    return p


def dropout_masks(rng: np.random.Generator, n: int, rate: float,
                  dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """Inverted dropout for the two hidden layers: each unit kept with chance 1 - rate and then
    scaled by 1 / (1 - rate), so the expected value of every unit is unchanged."""
    keep = 1.0 - rate
    return tuple((rng.random((n, 256)) < keep).astype(dtype) / dtype(keep) for _ in range(2))


def _forward(p, x, masks=None):
    def gate(a, m):  # ReLU on and, with dropout, unit kept (and scaled); bool keeps the dtype
        return a > 0 if m is None else (a > 0) * m

    m1, m2 = masks if masks is not None else (None, None)
    a1 = x @ p["fc1.W"].T + p["fc1.b"]
    g1 = gate(a1, m1)
    h1 = a1 * g1
    a2 = h1 @ p["fc2.W"].T + p["fc2.b"]
    g2 = gate(a2, m2)
    h2 = a2 * g2
    return h2 @ p["fc3.W"].T + p["fc3.b"], (x, h1, h2, g1, g2)


def forward(p: dict, x: np.ndarray, masks=None) -> np.ndarray:
    return _forward(p, x, masks)[0]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(1, keepdims=True))  # shift so the largest is e^0: no overflow
    return z / z.sum(1, keepdims=True)


def predict_proba(p: dict, x: np.ndarray, masks=None) -> np.ndarray:
    return softmax(forward(p, x, masks))


def softmax_xent(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean log loss and its gradient w.r.t. the logits (softmax minus one-hot, over n)."""
    n = len(y)
    shifted = logits - logits.max(1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    d = np.exp(log_p)
    d[np.arange(n), y] -= 1
    return float(-log_p[np.arange(n), y].mean()), d / n


def loss_grads(p: dict, x: np.ndarray, y: np.ndarray, masks=None) -> tuple[float, dict]:
    logits, (x, h1, h2, g1, g2) = _forward(p, x, masks)
    loss, d3 = softmax_xent(logits, y)
    d2 = (d3 @ p["fc3.W"]) * g2  # a dropped unit passes no gradient, a kept one is scaled
    d1 = (d2 @ p["fc2.W"]) * g1
    g = {}
    for name, d, a in (("fc3", d3, h2), ("fc2", d2, h1), ("fc1", d1, x)):
        g[f"{name}.W"] = d.T @ a
        g[f"{name}.b"] = d.sum(0)
    return loss, g


def adam_init(p: dict) -> dict:
    return {"t": 0, "m": {k: np.zeros_like(v) for k, v in p.items()},
            "v": {k: np.zeros_like(v) for k, v in p.items()}}


def adam_step(p: dict, grads: dict, state: dict, lr: float = 1e-3,
              betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8) -> tuple[dict, dict]:
    """torch.optim.Adam: running means of g and g², bias-corrected, step = lr·m̂ / (√v̂ + eps)."""
    b1, b2 = betas
    t = state["t"] + 1
    m = {k: b1 * state["m"][k] + (1 - b1) * grads[k] for k in p}
    v = {k: b2 * state["v"][k] + (1 - b2) * grads[k] ** 2 for k in p}
    c1, c2 = 1 - b1 ** t, 1 - b2 ** t
    new = {k: (p[k] - lr / c1 * m[k] / (np.sqrt(v[k] / c2) + eps)).astype(p[k].dtype) for k in p}
    return new, {"t": t, "m": m, "v": v}
