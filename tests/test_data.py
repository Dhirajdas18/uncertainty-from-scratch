import numpy as np
import pytest

from unc import data

needs_data = pytest.mark.skipif(
    not data.available(), reason="Fashion-MNIST not cached; set UNC_DOWNLOAD=1 to fetch it"
)


@pytest.fixture(scope="module")
def splits():
    return data.splits()


@needs_data
def test_split_sizes(splits):
    assert {k: len(v[1]) for k, v in splits.items()} == {
        "train": 43_000, "val": 5_000, "test_seen": 8_000, "test_unseen": 2_000}
    assert (np.bincount(splits["val"][1]) == 625).all()
    again = data.splits()
    for k in splits:
        assert np.array_equal(splits[k][0], again[k][0])


@needs_data
def test_train_val_disjoint():
    tr, va = data.split_indices()
    assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == 48_000


@needs_data
def test_no_unseen_in_seen_splits(splits):
    for k in ("train", "val", "test_seen"):
        assert splits[k][1].min() == 0 and splits[k][1].max() == 7
    assert set(np.unique(splits["test_unseen"][1])) == {1, 8}


@needs_data
def test_seen_labels_roundtrip():
    _, y = data.load(train=False)
    seen = np.isin(y, data.SEEN)
    y_new = data.to_seen(y[seen])
    assert all(data.CLASSES_SEEN[a] == data.CLASSES[b] for a, b in zip(y_new, y[seen], strict=True))


@needs_data
def test_stats_match_constants():
    mean, std = data.stats()
    assert abs(mean - data.MEAN) < 1e-6 and abs(std - data.STD) < 1e-6


@needs_data
def test_normalised_train_is_standard(splits):
    X = splits["train"][0]
    assert X.dtype == np.float32 and X.shape[1] == 784
    assert abs(X.mean()) < 1e-4 and abs(X.std() - 1) < 1e-4


def test_sha256_pinned(tmp_path):
    bad = tmp_path / "x.gz"
    bad.write_bytes(b"not the real file")
    with pytest.raises(ValueError, match="SHA-256"):
        data._check(bad, "train-labels-idx1-ubyte")
