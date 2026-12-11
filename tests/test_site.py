import json
import re
from pathlib import Path

import numpy as np

from unc import data, mlp

SITE = Path(__file__).parents[1] / "site"


def test_js_constants_match_python():
    js = (SITE / "mlp.js").read_text()
    assert float(re.search(r"MEAN = ([\d.]+)", js)[1]) == data.MEAN
    assert float(re.search(r"STD = ([\d.]+)", js)[1]) == data.STD
    lab = (SITE / "lab.js").read_text()
    names = re.search(r"SEEN_NAMES = \[(.*?)\]", lab)[1]
    assert [n.strip(' "') for n in names.split(",")] == list(data.CLASSES_SEEN)
    assert "fc3: [8, 256]" in js and mlp.SIZES["fc3"] == (8, 256)


def test_readout_announces_entropy():
    lab = (SITE / "lab.js").read_text()
    # one net's entropy and the ensemble's entropy both reach the aria-live readout
    assert re.search(r'const one = `[^`]*Entropy \$\{h\.toFixed', lab)
    assert re.search(r'readout"\)\.textContent = `\$\{one\}[^`]*\$\{total\.toFixed', lab)


def test_readout_announces_entropy_split():
    lab = (SITE / "lab.js").read_text()
    # the topic's point, "each unsure" vs "disagree", must reach the aria-live readout
    assert re.search(r'readout"\)\.textContent = `[^`]*\$\{split\}', lab)
    css = (SITE / "lab.css").read_text()
    assert ".split { display: none" not in css and ", .split { display: none" not in css


def test_lab_dropout_rate_matches_training():
    from unc import train
    lab = (SITE / "lab.js").read_text()
    assert float(re.search(r"DROPOUT_RATE = ([\d.]+)", lab)[1]) == train.DROPOUT["rate"]
    assert (SITE / "weights" / "d0.json").exists()


def test_lab_temperature_matches_fit():
    # fit on the net the lab actually ships (float16 s0), so this holds on any machine: CI retrains
    # s0 and its float32 weights differ slightly from the ones trained here
    import base64

    from unc import temperature
    w = json.loads((SITE / "weights" / "s0.json").read_text())
    p = {k: np.frombuffer(base64.b64decode(v["b64"]), "<f2").astype(np.float32).reshape(v["shape"])
         for k, v in w.items()}
    Xv, yv = data.splits()["val"]
    got = json.loads((SITE / "data" / "temperature.json").read_text())["s0"]
    assert abs(got - temperature.fit(mlp.forward(p, Xv), yv)) < 0.005
    lab = (SITE / "lab.js").read_text()
    assert "data/temperature.json" in lab and "calibrated" in lab  # used, and said in the readout
