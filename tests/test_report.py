import json

import pytest

from unc import data, report, train

pytestmark = pytest.mark.skipif(
    not data.available(), reason="Fashion-MNIST not cached; set UNC_DOWNLOAD=1 to fetch it"
)


def test_topic1_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "get", lambda seed: train.train(seed, epochs=1, limit=300)[0])
    r = report.topic1(out=tmp_path, seeds=(0, 1), animate=False)
    saved = json.loads((tmp_path / "data" / "t1.json").read_text())
    assert saved == r
    assert len(r["seen_acc"]["per_seed"]) == 2
    for k in ("seen_acc", "share_sure_unseen", "share_sure_seen"):
        assert r[k]["min"] <= r[k]["mean"] <= r[k]["max"]
    assert len(r["worst"]) == 10
    assert all(w["class"] in ("Trouser", "Bag") for w in r["worst"])
    ps = [w["p"] for w in r["worst"]]
    assert ps == sorted(ps, reverse=True)
    for name in ("t1_confidence.png", "t1_examples.png"):
        assert (tmp_path / "img" / name).stat().st_size > 1000
