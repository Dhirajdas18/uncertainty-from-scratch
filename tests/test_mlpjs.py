"""mlp.js (the browser lab) must give the same outputs as unc.mlp."""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from unc import data, mlp, site_data, train

MLP_JS = Path(__file__).parents[1] / "site" / "mlp.js"


def as_float16(p):
    return {k: v.astype(np.float16).astype(np.float32) for k, v in p.items()}


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_mlpjs_matches_numpy(tmp_path):
    p = mlp.init(0)
    raw = np.random.default_rng(0).integers(0, 256, (5, 784)).astype(np.uint8)
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"w": site_data.weights_json(p), "X": raw.tolist()}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ decodeWeights, forward }} from {json.dumps(MLP_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const p = decodeWeights(d.w);
const run = (x) => Array.from(forward(p, Float32Array.from(x, (v) => v / 255)));
console.log(JSON.stringify(d.X.map(run)));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    js = np.array(json.loads(res.stdout))
    assert np.abs(js - mlp.forward(as_float16(p), data.normalise(raw))).max() < 1e-4
    assert np.abs(js - mlp.forward(p, data.normalise(raw))).max() < 1e-2


def test_lab_items_ten_per_class():
    y = np.repeat(np.arange(10), 12)[::-1].copy()
    X = np.random.default_rng(1).integers(0, 256, (120, 784)).astype(np.uint8)
    d = site_data.lab_items(X, y)
    assert len(d["index"]) == 100 and d["index"] == sorted(d["index"])
    assert np.bincount(d["label"]).tolist() == [10] * 10
    assert d["seen"] == [lab not in data.UNSEEN for lab in d["label"]]
    import base64
    back = np.frombuffer(base64.b64decode(d["b64"][0]), np.uint8)
    assert np.array_equal(back, X[d["index"][0]])


@pytest.mark.skipif(not data.available(), reason="Fashion-MNIST not cached")
def test_float16_same_top_class():
    X, y = data.load(train=False)
    d = site_data.lab_items(X, y)
    x = data.normalise(X[d["index"]])
    for seed in range(5):  # the shipped networks
        p = train.get(seed)
        a, b = mlp.predict_proba(p, x), mlp.predict_proba(as_float16(p), x)
        flips = np.flatnonzero(a.argmax(1) != b.argmax(1))
        top2 = np.sort(a[flips], 1)[:, -2:]
        # float16 may only flip a near-tie (net 1, item 42: 40.983% vs 40.982%)
        assert (top2[:, 1] - top2[:, 0] < 1e-3).all(), seed
        assert len(flips) <= 1, seed


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.skipif(not data.available(), reason="Fashion-MNIST not cached")
def test_entropyjs_matches_numpy(tmp_path):
    from unc import metrics
    p = train.get(0)  # the shipped network: confident answers, entropy near 0
    X, y = data.load(train=False)
    raw = X[site_data.lab_items(X, y)["index"]]
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"w": site_data.weights_json(p), "X": raw.tolist()}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ decodeWeights, entropy, forward, softmax }} from {json.dumps(MLP_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const p = decodeWeights(d.w);
const run = (x) => entropy(softmax(forward(p, Float32Array.from(x, (v) => v / 255))));
console.log(JSON.stringify(d.X.map(run)));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    want = metrics.entropy(mlp.predict_proba(as_float16(p), data.normalise(raw)))
    assert np.abs(np.array(json.loads(res.stdout)) - want).max() < 1e-4


@pytest.mark.skipif(shutil.which("node") is None or not data.available(),
                    reason="node or Fashion-MNIST missing")
def test_ensemblejs_matches_numpy(tmp_path):
    from unc import ensemble
    ps = [train.get(s) for s in range(5)]
    X, y = data.load(train=False)
    raw = X[site_data.lab_items(X, y)["index"]]
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"w": [site_data.weights_json(p) for p in ps], "X": raw.tolist()}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ average, decodeWeights, forward, softmax }} from {json.dumps(MLP_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const nets = d.w.map(decodeWeights);
const px = (x) => Float32Array.from(x, (v) => v / 255);
const run = (x) => average(nets.map((p) => softmax(forward(p, px(x)))));
console.log(JSON.stringify(d.X.map(run)));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    want = ensemble.average(np.stack([mlp.predict_proba(as_float16(p), data.normalise(raw))
                                      for p in ps]))
    assert np.abs(np.array(json.loads(res.stdout)) - want).max() < 1e-4


def test_site_ships_five_nets():
    from pathlib import Path
    site = Path(__file__).parents[1] / "site" / "weights"
    assert sorted(p.name for p in site.glob("s*.json")) == [f"s{i}.json" for i in range(5)]
    rate = train.DROPOUT["rate"]
    if not (train.RUNS / f"s0-{train.cache_key(rate)}.npz").exists():
        # 28 float32 epochs do not retrain bit-for-bit on another CPU (CI): check where trained
        pytest.skip("dropout net 0 not cached here")
    assert json.loads((site / "d0.json").read_text()) == site_data.weights_json(
        train.get(0, dropout=rate))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_dropoutjs_matches_numpy(tmp_path):
    p = mlp.init(6)
    raw = np.random.default_rng(8).integers(0, 256, (5, 784)).astype(np.uint8)
    m1, m2 = mlp.dropout_masks(np.random.default_rng(9), 5, 0.3)
    path = tmp_path / "case.json"
    path.write_text(json.dumps({"w": site_data.weights_json(p), "X": raw.tolist(),
                                "m1": m1.tolist(), "m2": m2.tolist()}))
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ decodeWeights, forward }} from {json.dumps(MLP_JS.as_uri())};
const d = JSON.parse(readFileSync({json.dumps(str(path))}, "utf8"));
const p = decodeWeights(d.w);
const f32 = (a) => Float32Array.from(a);
const masks = (i) => [f32(d.m1[i]), f32(d.m2[i])];
const run = (x, i) => Array.from(forward(p, f32(x.map((v) => v / 255)), masks(i)));
console.log(JSON.stringify(d.X.map(run)));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    want = mlp.forward(as_float16(p), data.normalise(raw), (m1, m2))
    assert np.abs(np.array(json.loads(res.stdout)) - want).max() < 1e-4


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_lab_dropout_passes_independent():
    # lab seeds pass t of picture i as i*7919 + t*104729 + 1: across the 5 passes, how many
    # times each unit is dropped must follow Binomial(5, 0.3), as for independent passes
    script = f"""
import {{ dropoutMasks }} from {json.dumps(MLP_JS.as_uri())};
const counts = [0, 0, 0, 0, 0, 0];
for (let i = 0; i < 300; i++) {{
  const ms = [0, 1, 2, 3, 4].map((t) => dropoutMasks(i * 7919 + t * 104729 + 1, 0.3));
  for (let l = 0; l < 2; l++) for (let u = 0; u < 256; u++)
    counts[ms.reduce((n, m) => n + (m[l][u] === 0), 0)]++;
}}
console.log(JSON.stringify(counts));
"""
    res = subprocess.run(["node", "--input-type=module", "-"], input=script,
                         capture_output=True, text=True, check=True)
    got = np.array(json.loads(res.stdout)) / (300 * 512)
    want = [math.comb(5, k) * 0.3**k * 0.7**(5 - k) for k in range(6)]
    assert np.abs(got - want).max() < 0.01, (got.round(3), np.round(want, 3))
