"""Fashion-MNIST: 60,000 training and 10,000 test pictures of clothing, 28x28 greyscale, 10 classes.

Read from the official files (zalandoresearch/fashion-mnist), pinned by commit and SHA-256.
Trousers and bags are held out: the networks never see them in training, so they are the
"never-seen" items. The other 8 classes are re-numbered 0-7. The seen training pictures are split
once into 43,000 for training and 5,000 for validation (choosing settings); the test pictures are
only ever scored. The 12,000 training trousers and bags are never used.
"""

import gzip
import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np

CLASSES = ("T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
UNSEEN = (1, 8)
SEEN = tuple(c for c in range(10) if c not in UNSEEN)
SPLIT = {"seed": 0, "val_per_class": 625}
CLASSES_SEEN = tuple(CLASSES[c] for c in SEEN)

ROOT = Path(os.environ.get("UNC_DATA", Path.home() / ".cache" / "unc" / "fashion"))
COMMIT = "b2617bb6d3ffa2e429640350f613e3291e10b141"
URL = (f"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/{COMMIT}"
       "/data/fashion/{}.gz")
SHA256 = {  # MD5s of these files equal the ones in the official README
    "train-images-idx3-ubyte": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}
# mean and std of the 43,000 training pictures' pixels in [0, 1] (data.stats(); checked by a test)
MEAN = 0.28575287
STD = 0.35135278


def available() -> bool:
    return all((ROOT / f"{n}.gz").exists() for n in SHA256) or bool(os.environ.get("UNC_DOWNLOAD"))


def _check(path: Path, name: str) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[name]:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {SHA256[name]}")


def _file(name: str) -> Path:
    path = ROOT / f"{name}.gz"
    if not path.exists():
        if not os.environ.get("UNC_DOWNLOAD"):
            raise FileNotFoundError(f"{path} missing; set UNC_DOWNLOAD=1 to fetch it")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        try:
            urllib.request.urlretrieve(URL.format(name), tmp)
            _check(tmp, name)  # a bad download never enters the cache
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    _check(path, name)
    return path


def load(train: bool) -> tuple[np.ndarray, np.ndarray]:
    """X uint8 (N, 784), y int64 (N,) with the original labels 0-9."""
    prefix = "train" if train else "t10k"
    with gzip.open(_file(f"{prefix}-images-idx3-ubyte")) as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
    with gzip.open(_file(f"{prefix}-labels-idx1-ubyte")) as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)
    return X, y


def to_seen(y: np.ndarray) -> np.ndarray:
    """Original labels of seen classes -> 0-7."""
    lookup = np.full(10, -1)
    lookup[list(SEEN)] = np.arange(len(SEEN))
    out = lookup[y]
    if (out < 0).any():
        raise ValueError("to_seen got a never-seen class")
    return out


def split_indices() -> tuple[np.ndarray, np.ndarray]:
    """Indices into the 48,000 seen training pictures: (train 43,000, val 5,000), stratified."""
    _, y = load(train=True)
    y = y[np.isin(y, SEEN)]
    rng = np.random.default_rng(SPLIT["seed"])
    n = SPLIT["val_per_class"]
    val = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:n] for c in SEEN])
    train = np.setdiff1d(np.arange(len(y)), val)
    return train, np.sort(val)


def stats() -> tuple[float, float]:
    X, y = load(train=True)
    tr, _ = split_indices()
    x = X[np.isin(y, SEEN)][tr].astype(np.float64) / 255
    return float(x.mean()), float(x.std())


def normalise(X: np.ndarray) -> np.ndarray:
    return ((X.astype(np.float32) / 255 - MEAN) / STD).astype(np.float32)


def splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """train / val / test_seen (labels 0-7) and test_unseen (labels 1 or 8), X normalised."""
    X, y = load(train=True)
    seen = np.isin(y, SEEN)
    X, y = X[seen], to_seen(y[seen])
    tr, va = split_indices()
    Xt, yt = load(train=False)
    s = np.isin(yt, SEEN)
    return {
        "train": (normalise(X[tr]), y[tr]),
        "val": (normalise(X[va]), y[va]),
        "test_seen": (normalise(Xt[s]), to_seen(yt[s])),
        "test_unseen": (normalise(Xt[~s]), yt[~s]),
    }
