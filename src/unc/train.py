"""Training one network: shuffled mini-batches, Adam, validation score after every epoch.

Trained weights are cached in runs/ (not committed): s{seed}-{key}.npz, where key is a hash of the
training settings, so changing a setting never reuses old weights.
"""

import functools
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from unc import data, mlp

SETTINGS = {"sizes": mlp.SIZES, "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "batch": 128,
            "epochs": 8, "data": data.COMMIT, "mean": data.MEAN, "std": data.STD,
            "unseen": data.UNSEEN, "split": data.SPLIT, "shuffle_offset": 1000}
RUNS = Path("runs")


@functools.cache
def _splits():
    return data.splits()


def cache_key() -> str:
    return hashlib.sha256(json.dumps(SETTINGS, sort_keys=True).encode()).hexdigest()[:8]


def train(seed: int, epochs: int | None = None,
          limit: int | None = None) -> tuple[dict, list[dict]]:
    s = SETTINGS
    X, y = _splits()["train"]
    Xv, yv = _splits()["val"]
    if limit:
        X, y = X[:limit], y[:limit]
    p = mlp.init(seed)
    state = mlp.adam_init(p)
    rng = np.random.default_rng(seed + s["shuffle_offset"])
    history = []
    for epoch in range(1, (epochs or s["epochs"]) + 1):
        order = rng.permutation(len(y))
        losses = []
        for i in range(0, len(y), s["batch"]):
            idx = order[i:i + s["batch"]]
            loss, g = mlp.loss_grads(p, X[idx], y[idx])
            p, state = mlp.adam_step(p, g, state, s["lr"], s["betas"], s["eps"])
            losses.append(loss * len(idx))
        logits = mlp.forward(p, Xv)
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(y),
                        "val_loss": mlp.softmax_xent(logits, yv)[0],
                        "val_acc": float((logits.argmax(1) == yv).mean())})
    return p, history


def get(seed: int) -> dict:
    """Weights for this seed under the current settings: from the cache, else trained and saved."""
    path = RUNS / f"s{seed}-{cache_key()}.npz"
    if not path.exists():
        p, _ = train(seed)
        RUNS.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, **p)
        tmp.replace(path)  # a half-written file never looks like a finished run
    with np.load(path) as f:
        return {k: f[k] for k in mlp.KEYS}
