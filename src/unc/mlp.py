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


def _forward(p, x):
    h1 = np.maximum(x @ p["fc1.W"].T + p["fc1.b"], 0)
    h2 = np.maximum(h1 @ p["fc2.W"].T + p["fc2.b"], 0)
    return h2 @ p["fc3.W"].T + p["fc3.b"], (x, h1, h2)


def forward(p: dict, x: np.ndarray) -> np.ndarray:
    return _forward(p, x)[0]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(1, keepdims=True))  # shift so the largest is e^0: no overflow
    return z / z.sum(1, keepdims=True)


def predict_proba(p: dict, x: np.ndarray) -> np.ndarray:
    return softmax(forward(p, x))


def softmax_xent(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean log loss and its gradient w.r.t. the logits (softmax minus one-hot, over n)."""
    n = len(y)
    shifted = logits - logits.max(1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    d = np.exp(log_p)
    d[np.arange(n), y] -= 1
    return float(-log_p[np.arange(n), y].mean()), d / n


def loss_grads(p: dict, x: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
    logits, (x, h1, h2) = _forward(p, x)
    loss, d3 = softmax_xent(logits, y)
    d2 = (d3 @ p["fc3.W"]) * (h2 > 0)
    d1 = (d2 @ p["fc2.W"]) * (h1 > 0)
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
