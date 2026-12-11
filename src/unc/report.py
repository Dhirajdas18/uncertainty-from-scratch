"""Reports: every number in the README comes from here. Each writes docs/img/*.png (+ GIF) and
docs/data/t{N}.json."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from unc import data, metrics, mlp, plots, train


def _summary(values) -> dict:
    v = [float(x) for x in values]
    return {"mean": float(np.mean(v)), "min": min(v), "max": max(v), "per_seed": v}


def _confidence_chart(top: np.ndarray, share: float, out: Path, animate: bool) -> None:
    edges = np.linspace(0.1, 1.0, 19)
    counts, _ = np.histogram(top, edges)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(edges[:-1], counts, width=0.05, align="edge", color=plots.SERIES[1],
           edgecolor=plots.SURFACE, linewidth=0.8)
    ax.axvline(0.9, color=plots.TEXT_2, lw=0.8, ls=":")
    ax.text(0.885, counts.max() * 0.95, f"{share:.1%} are\n≥ 90% sure", ha="right", va="top",
            fontsize=9, color=plots.TEXT)
    ax.set_xlim(0.1, 1.0)
    ax.set_xlabel("confidence of the top answer")
    ax.set_ylabel("items")
    ax.set_title(f"One network on {len(top):,} trousers and bags it never saw")
    plots.save(fig, out, "t1_confidence", animate)


def _examples_chart(X: np.ndarray, worst: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(8, 4.8))
    for ax, w in zip(axes.flat, worst, strict=True):
        ax.imshow(X[w["index"]].reshape(28, 28), cmap="gray_r")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        sure = ">99.9%" if w["p"] >= 0.9995 else f"{w['p']:.1%}"  # never print a rounded 100%
        ax.set_title(f"{w['guess']} {sure}", fontsize=9, color=plots.SERIES[7])
        ax.set_xlabel(f"really: {w['class']}", fontsize=8, color=plots.TEXT_2)
    fig.suptitle("Its most confident mistakes on never-seen items (not typical ones)",
                 x=0.02, ha="left", fontsize=12, fontweight="semibold", color=plots.TEXT)
    fig.tight_layout(h_pad=1.6)
    plots.save(fig, out, "t1_examples", animate=False)  # pictures: nothing to grow


def topic1(out: Path = Path("docs"), seeds=range(25), animate: bool = True) -> dict:
    plots.style()
    s = data.splits()
    (Xs, ys), (Xu, yu) = s["test_seen"], s["test_unseen"]
    acc, sure_u, sure_s = [], [], []
    start = time.perf_counter()
    for seed in seeds:
        p = train.get(seed)
        Ps, Pu = mlp.predict_proba(p, Xs), mlp.predict_proba(p, Xu)
        acc.append(metrics.accuracy(Ps, ys))
        sure_u.append(metrics.share_sure(Pu))
        sure_s.append(metrics.share_sure(Ps))
        if seed == seeds[0]:
            P0 = Pu
    seconds = time.perf_counter() - start
    top = P0.max(1)
    worst = [{"index": int(i), "class": data.CLASSES[yu[i]],
              "guess": data.CLASSES_SEEN[P0[i].argmax()], "p": float(top[i])}
             for i in np.argsort(-top, kind="stable")[:10]]
    Xt, yt = data.load(train=False)
    X_raw = Xt[~np.isin(yt, data.SEEN)]  # same order as test_unseen
    _confidence_chart(top, sure_u[0], out / "img", animate)
    _examples_chart(X_raw, worst, out / "img")
    r = {"seen_acc": _summary(acc), "share_sure_unseen": _summary(sure_u),
         "share_sure_seen": _summary(sure_s), "epochs": train.SETTINGS["epochs"],
         "seeds": len(acc), "seconds_scoring": seconds, "worst": worst}
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t1.json").write_text(json.dumps(r, indent=1) + "\n")
    return r
