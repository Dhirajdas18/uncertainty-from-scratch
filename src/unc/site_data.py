"""Files the lab loads: five networks' weights (seeds 0-4) as base64 float16, and 100 test items."""

import base64
import json
from pathlib import Path

import numpy as np

from unc import abstain, data, ensemble, metrics, mlp, temperature, train


def weights_json(p: dict) -> dict:
    return {k: {"shape": list(p[k].shape),
                "b64": base64.b64encode(np.ascontiguousarray(p[k], "<f2").tobytes()).decode()}
            for k in mlp.KEYS}


def lab_items(X: np.ndarray, y: np.ndarray, per_class: int = 10) -> dict:
    """The first per_class test items of each of the 10 classes, by test index: uint8 base64."""
    idx = np.sort(np.concatenate([np.flatnonzero(y == c)[:per_class] for c in range(10)]))
    return {"index": idx.tolist(), "label": y[idx].tolist(),
            "seen": [bool(c not in data.UNSEEN) for c in y[idx]],
            "b64": [base64.b64encode(X[i].tobytes()).decode() for i in idx]}


def write(out: Path = Path("site")) -> None:
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "weights").mkdir(parents=True, exist_ok=True)
    (out / "data" / "items.json").write_text(json.dumps(lab_items(*data.load(train=False))))
    for seed in range(5):  # the first headline ensemble
        (out / "weights" / f"s{seed}.json").write_text(json.dumps(weights_json(train.get(seed))))
    d0 = train.get(0, dropout=train.DROPOUT["rate"])  # Monte Carlo dropout (topic 4)
    (out / "weights" / "d0.json").write_text(json.dumps(weights_json(d0)))
    Xv, yv = data.splits()["val"]  # temperature for net s0, fitted on seen validation (topic 5)
    T = temperature.fit(mlp.forward(train.get(0), Xv), yv)
    (out / "data" / "temperature.json").write_text(json.dumps({"s0": T}))
    # "I don't know" thresholds by the topic 6 rule, for s0 and for s0-s4 together
    Ps = np.stack([mlp.predict_proba(train.get(i), Xv) for i in range(5)])
    tau = {"s0": abstain.threshold(metrics.entropy(Ps[0])),
           "ensemble": abstain.threshold(metrics.entropy(ensemble.average(Ps)))}
    (out / "data" / "threshold.json").write_text(json.dumps(tau))
