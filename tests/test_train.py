import numpy as np
import pytest

from unc import data, train

pytestmark = pytest.mark.skipif(
    not data.available(), reason="Fashion-MNIST not cached; set UNC_DOWNLOAD=1 to fetch it"
)


def test_train_lowers_loss():
    _, hist = train.train(seed=0, epochs=2, limit=2000)
    assert [h["epoch"] for h in hist] == [1, 2]
    assert hist[1]["val_loss"] < hist[0]["val_loss"]
    assert 0.5 < hist[1]["val_acc"] <= 1


def test_same_seed_same_weights():
    a, _ = train.train(seed=1, epochs=1, limit=500)
    b, _ = train.train(seed=1, epochs=1, limit=500)
    c, _ = train.train(seed=2, epochs=1, limit=500)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["fc1.W"], c["fc1.W"])


def test_cache_key_changes(monkeypatch):
    k = train.cache_key()
    monkeypatch.setitem(train.SETTINGS, "lr", 2e-3)
    assert train.cache_key() != k


def test_get_uses_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    monkeypatch.setitem(train.SETTINGS, "epochs", 1)
    real = train.train
    monkeypatch.setattr(train, "train", lambda seed, *a, **kw: real(seed, limit=300))
    first = train.get(7)
    assert len(list(tmp_path.glob("s7-*.npz"))) == 1

    def boom(*a, **kw):
        raise AssertionError("trained again")

    monkeypatch.setattr(train, "train", boom)
    again = train.get(7)
    assert all(np.array_equal(first[k], again[k]) for k in first)


def test_cache_key_covers_data_choices():
    assert train.SETTINGS["unseen"] == data.UNSEEN
    assert train.SETTINGS["split"] == {"seed": 0, "val_per_class": 625}
    assert train.SETTINGS["shuffle_offset"] == 1000


def test_plain_cache_key_unchanged():
    assert train.cache_key() == "cc3cea23"  # topic 1-3 nets must stay valid
    assert train.key_settings(0.0) == train.SETTINGS
    assert train.key_settings(0.2)["dropout"] == 0.2


def test_dropout_training_runs():
    p, hist = train.train(seed=0, epochs=1, limit=500, dropout=0.3, mc_val=2)
    assert "val_loss_mc" in hist[0] and np.isfinite(hist[0]["val_loss_mc"])
    q, _ = train.train(seed=0, epochs=1, limit=500)
    assert not np.array_equal(p["fc1.W"], q["fc1.W"])
