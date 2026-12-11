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

from unc import data, metrics, mlp

SETTINGS = {"sizes": mlp.SIZES, "lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "batch": 128,
            "epochs": 8, "data": data.COMMIT, "mean": data.MEAN, "std": data.STD,
            "unseen": data.UNSEEN, "split": data.SPLIT, "shuffle_offset": 1000}
RUNS = Path("runs")
# dropout nets (topic 4): rate and epochs chosen on seen validation (see notes PROGRESS)
DROPOUT = {"rate": None, "epochs": None}


@functools.cache
def _splits():
    return data.splits()


def key_settings(dropout: float = 0.0) -> dict:
    """Plain nets keep exactly SETTINGS, so their cached weights stay valid."""
    if not dropout:
        return SETTINGS
    return {**SETTINGS, "dropout": dropout, "epochs": DROPOUT["epochs"]}


def cache_key(dropout: float = 0.0) -> str:
    raw = json.dumps(key_settings(dropout), sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()[:8]


def train(seed: int, epochs: int | None = None, limit: int | None = None,
          dropout: float = 0.0, mc_val: int = 0) -> tuple[dict, list[dict]]:
    """mc_val > 0 also scores validation with dropout on, averaging mc_val passes (fixed masks)."""
    s = SETTINGS
    X, y = _splits()["train"]
    Xv, yv = _splits()["val"]
    if limit:
        X, y = X[:limit], y[:limit]
    p = mlp.init(seed)
    state = mlp.adam_init(p)
    rng = np.random.default_rng(seed + s["shuffle_offset"])
    mask_rng = np.random.default_rng(seed + 2000)
    history = []
    for epoch in range(1, (epochs or s["epochs"]) + 1):
        order = rng.permutation(len(y))
        losses = []
        for i in range(0, len(y), s["batch"]):
            idx = order[i:i + s["batch"]]
            masks = mlp.dropout_masks(mask_rng, len(idx), dropout) if dropout else None
            loss, g = mlp.loss_grads(p, X[idx], y[idx], masks)
            p, state = mlp.adam_step(p, g, state, s["lr"], s["betas"], s["eps"])
            losses.append(loss * len(idx))
        logits = mlp.forward(p, Xv)
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(y),
                        "val_loss": mlp.softmax_xent(logits, yv)[0],
                        "val_acc": float((logits.argmax(1) == yv).mean())})
        if mc_val:
            v_rng = np.random.default_rng(seed + 3000)  # same masks every epoch: comparable
            P = np.mean([mlp.predict_proba(p, Xv, mlp.dropout_masks(v_rng, len(yv), dropout))
                         for _ in range(mc_val)], axis=0)
            history[-1]["val_loss_mc"] = metrics.log_loss(P, yv)
    return p, history


def get(seed: int, dropout: float = 0.0) -> dict:
    """Weights for this seed under the current settings: from the cache, else trained and saved."""
    path = RUNS / f"s{seed}-{cache_key(dropout)}.npz"
    if not path.exists():
        p, _ = train(seed, key_settings(dropout)["epochs"], dropout=dropout)
        RUNS.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, **p)
        tmp.replace(path)  # a half-written file never looks like a finished run
    with np.load(path) as f:
        return {k: f[k] for k in mlp.KEYS}
