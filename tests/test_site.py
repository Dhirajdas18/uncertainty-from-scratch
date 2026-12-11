import json
import re
from pathlib import Path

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
    from unc import temperature, train
    Xv, yv = data.splits()["val"]
    want = temperature.fit(mlp.forward(train.get(0), Xv), yv)
    assert json.loads((SITE / "data" / "temperature.json").read_text()) == {"s0": want}
    lab = (SITE / "lab.js").read_text()
    assert "data/temperature.json" in lab and "calibrated" in lab  # used, and said in the readout
