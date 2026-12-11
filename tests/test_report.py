import json

import pytest

from unc import data, ensemble, metrics, report, train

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


def test_topic2_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "get", lambda seed: train.train(seed, epochs=1, limit=300)[0])
    r = report.topic2(out=tmp_path, seeds=(0, 1), animate=False)
    assert json.loads((tmp_path / "data" / "t2.json").read_text()) == r
    for k in ("auroc_entropy", "auroc_maxprob"):
        assert len(r[k]["per_seed"]) == 2 and 0 <= r[k]["min"] <= r[k]["max"] <= 1
    assert 0 <= r["entropy_better"] <= 2
    for name in ("t2_entropy.png", "t2_roc.png"):
        assert (tmp_path / "img" / name).stat().st_size > 1000


def test_topic3_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "get", lambda seed: train.train(seed, epochs=1, limit=300)[0])
    r = report.topic3(out=tmp_path, seeds=range(4), size=2, sizes=(1, 2), animate=False)
    assert json.loads((tmp_path / "data" / "t3.json").read_text()) == r
    assert len(r["single"]["auroc_entropy"]["per_seed"]) == 4
    assert len(r["ensemble"]["auroc_entropy"]["per_seed"]) == 2
    assert [s["k"] for s in r["size"]] == [1, 2]
    assert 0 <= r["paired"]["beats_best_member"] <= r["paired"]["beats_member_mean"] + 2
    for name in ("t3_confidence.png", "t3_size.png", "t3_votes.png"):
        assert (tmp_path / "img" / name).stat().st_size > 1000


def test_topic4_writes_outputs(tmp_path, monkeypatch):
    def tiny(seed, dropout=0.0):
        return train.train(seed, epochs=1, limit=300, dropout=dropout)[0]

    monkeypatch.setattr(train, "get", tiny)
    r = report.topic4(out=tmp_path, seeds=range(2), plain_seeds=range(4), ens_size=2,
                      T=2, Ts=(1, 2), animate=False)
    assert json.loads((tmp_path / "data" / "t4.json").read_text()) == r
    assert set(r["methods"]) == {"plain", "dropout_off", "mc_dropout", "ensemble"}
    assert len(r["methods"]["mc_dropout"]["auroc_entropy"]["per_seed"]) == 2
    assert len(r["methods"]["ensemble"]["auroc_entropy"]["per_seed"]) == 2
    assert [p["T"] for p in r["passes"]] == [1, 2]
    assert r["passes"][-1]["auroc_entropy"] == r["methods"]["mc_dropout"]["auroc_entropy"]
    for name in ("t4_methods.png", "t4_passes.png"):
        assert (tmp_path / "img" / name).stat().st_size > 1000


def test_topic5_writes_outputs(tmp_path, monkeypatch):
    def tiny(seed, dropout=0.0):
        return train.train(seed, epochs=1, limit=300)[0]

    monkeypatch.setattr(train, "get", tiny)
    r = report.topic5(out=tmp_path, seeds=range(4), ens_size=2, animate=False)
    assert json.loads((tmp_path / "data" / "t5.json").read_text()) == r
    m = r["methods"]
    assert set(m) == {"plain", "plain_T", "ensemble", "ensemble_T"}
    assert m["plain"]["seen_acc"] == m["plain_T"]["seen_acc"]  # T never changes the top class
    assert m["ensemble"]["seen_acc"] == m["ensemble_T"]["seen_acc"]
    assert len(r["T"]["plain"]["per_seed"]) == 4 and len(r["T"]["ensemble"]["per_seed"]) == 2
    assert m["plain_T"]["val_logloss"]["mean"] <= m["plain"]["val_logloss"]["mean"]  # fit's goal
    assert 0 <= m["plain"]["share_sure_seen"]["mean"] <= 1  # T softens seen answers too: show it
    ys = data.splits()["test_seen"][1]
    for j, g in enumerate(ensemble.groups(4, 2)):  # untempered ensemble = topic 3's average
        P = ensemble.average(ensemble.probs(g, data.splits()["test_seen"][0]))
        assert abs(m["ensemble"]["seen_acc"]["per_seed"][j] - metrics.accuracy(P, ys)) < 1e-12
    for name in ("t5_reliability.png", "t5_effect.png"):
        assert (tmp_path / "img" / name).stat().st_size > 1000


def test_topic6_writes_outputs(tmp_path, monkeypatch):
    from unc import abstain, mcdropout, mlp

    def tiny(seed, dropout=0.0):
        return train.train(seed, epochs=1, limit=300, dropout=dropout)[0]

    seen_seeds, real = [], mcdropout.passes

    def spy(p, X, rate, T, seed):
        seen_seeds.append(seed)
        return real(p, X, rate, T, seed)

    monkeypatch.setattr(train, "get", tiny)
    monkeypatch.setattr(mcdropout, "passes", spy)
    r = report.topic6(out=tmp_path, seeds=range(4), drop_seeds=range(2), ens_size=2, animate=False)
    assert json.loads((tmp_path / "data" / "t6.json").read_text()) == r
    assert set(r["methods"]) == {"plain", "plain_T", "mc_dropout", "ensemble", "ensemble_T"}
    assert sorted(seen_seeds) == [0, 1, 500, 501, 1000, 1001]  # val masks: own stream
    # tau comes from seen validation only
    Xv = data.splits()["val"][0]
    want = abstain.threshold(metrics.entropy(mlp.predict_proba(tiny(0), Xv)))
    assert abs(r["methods"]["plain"]["tau"]["per_seed"][0] - want) < 1e-9
    for name in ("t6_methods.png", "t6_curve.png"):
        assert (tmp_path / "img" / name).stat().st_size > 1000
