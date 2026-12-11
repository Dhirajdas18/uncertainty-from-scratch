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
    # the entropy value reaches the aria-live readout when an item is picked
    assert re.search(r'readout"\)\.textContent =\s*`[^`]*Entropy \$\{h\.toFixed', lab)
