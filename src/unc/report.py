"""Reports: every number in the README comes from here. Each writes docs/img/*.png (+ GIF) and
docs/data/t{N}.json."""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from unc import abstain, data, ensemble, mcdropout, metrics, mlp, plots, temperature, train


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


def _entropy_chart(H_seen: np.ndarray, H_unseen: np.ndarray, out: Path, animate: bool) -> None:
    edges = np.linspace(0, np.log(8), 25)
    w = edges[1] - edges[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for H, color, label, shift in ((H_seen, plots.SERIES[0], "seen classes (8,000)", 0.0),
                                   (H_unseen, plots.SERIES[1], "never seen (2,000)", 0.5)):
        share, _ = np.histogram(H, edges)
        ax.bar(edges[:-1] + shift * w, share / len(H), width=w / 2, align="edge", color=color,
               label=label)
    ax.set_xlim(0, np.log(8))
    ax.set_xlabel("entropy of the answer (0 = certain, ln 8 ≈ 2.08 = all 8 classes equal)")
    ax.set_ylabel("share of items")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(loc="upper right")
    ax.set_title("One network: never-seen items are more unsure, but overlap a lot")
    plots.save(fig, out, "t2_entropy", animate)


def _roc_chart(curves: dict, out: Path, animate: bool) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    ax.plot([0, 1], [0, 1], color=plots.MUTED, lw=1, ls="--")
    ax.text(0.62, 0.55, "chance (0.5)", fontsize=8.5, color=plots.TEXT_2, rotation=45)
    for (name, (fpr, tpr, a)), color in zip(curves.items(), (plots.SERIES[1], plots.SERIES[0]),
                                            strict=True):
        ax.plot(fpr, tpr, color=color, label=f"{name}: AUROC {a:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("seen items wrongly flagged")
    ax.set_ylabel("never-seen items caught")
    ax.legend(loc="lower right")
    ax.set_title("Flagging 'unsure' answers, seed 0")
    plots.save(fig, out, "t2_roc", animate)


def topic2(out: Path = Path("docs"), seeds=range(25), animate: bool = True) -> dict:
    plots.style()
    s = data.splits()
    Xs, Xu = s["test_seen"][0], s["test_unseen"][0]
    a_ent, a_max, h_seen, h_unseen = [], [], [], []
    for seed in seeds:
        p = train.get(seed)
        Ps, Pu = mlp.predict_proba(p, Xs), mlp.predict_proba(p, Xu)
        Hs, Hu = metrics.entropy(Ps), metrics.entropy(Pu)
        a_ent.append(metrics.auroc(Hu, Hs))
        a_max.append(metrics.auroc(-Pu.max(1), -Ps.max(1)))  # lower top probability = more unsure
        h_seen.append(Hs.mean())
        h_unseen.append(Hu.mean())
        if seed == seeds[0]:
            first = (Ps, Pu, Hs, Hu)
    Ps, Pu, Hs, Hu = first
    _entropy_chart(Hs, Hu, out / "img", animate)
    _roc_chart({"entropy": (*metrics.roc_curve(Hu, Hs), a_ent[0]),
                "top probability": (*metrics.roc_curve(-Pu.max(1), -Ps.max(1)), a_max[0])},
               out / "img", animate)
    r = {"auroc_entropy": _summary(a_ent), "auroc_maxprob": _summary(a_max),
         "entropy_mean_seen": _summary(h_seen), "entropy_mean_unseen": _summary(h_unseen),
         "entropy_better": int(sum(e > m for e, m in zip(a_ent, a_max, strict=True))),
         "seeds": len(a_ent)}
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t2.json").write_text(json.dumps(r, indent=1) + "\n")
    return r


def _scores(Ps: np.ndarray, Pu: np.ndarray, ys: np.ndarray) -> dict:
    """Ps, Pu: (M nets, N, 8) on seen and never-seen test items; M = 1 for a single net."""
    P, Q = ensemble.average(Ps), ensemble.average(Pu)
    ds, du = ensemble.decompose(Ps), ensemble.decompose(Pu)
    out = {"seen_acc": metrics.accuracy(P, ys), "seen_logloss": metrics.log_loss(P, ys),
           "share_sure_unseen": metrics.share_sure(Q),
           "auroc_entropy": metrics.auroc(du["total"], ds["total"])}
    if len(Ps) > 1:
        out["auroc_disagreement"] = metrics.auroc(du["disagreement"], ds["disagreement"])
        out["auroc_expected"] = metrics.auroc(du["expected"], ds["expected"])
    return out


def _collect(rows: list[dict]) -> dict:
    return {k: _summary([r[k] for r in rows]) for k in rows[0]}


def _t3_confidence(one: np.ndarray, ens: np.ndarray, out: Path, animate: bool) -> None:
    edges = np.linspace(0.1, 1.0, 19)
    c1, _ = np.histogram(one, edges)
    c5, _ = np.histogram(ens, edges)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(edges[:-1], c1, width=0.05, align="edge", color=plots.MUTED, alpha=0.55,
           edgecolor=plots.SURFACE, linewidth=0.8,
           label=f"1 network: {(one >= 0.9).mean():.1%} at least 90% sure")
    ax.step(edges, np.r_[c5, c5[-1]], where="post", color=plots.SERIES[1], lw=2.2,
            label=f"5 networks: {(ens >= 0.9).mean():.1%} at least 90% sure")
    ax.axvline(0.9, color=plots.TEXT_2, lw=0.8, ls=":")
    ax.set_xlim(0.1, 1.0)
    ax.set_xlabel("confidence of the top answer")
    ax.set_ylabel("items")
    ax.legend(loc="upper left")
    ax.set_title(f"How sure on {len(one):,} never-seen trousers and bags")
    plots.save(fig, out, "t3_confidence", animate)


def _t3_size(size: list[dict], out: Path, animate: bool) -> None:
    ks = [s["k"] for s in size]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, key, title, fmt in (
            (axes[0], "share_sure_unseen", "Never-seen items ≥ 90% sure (lower is better)",
             lambda v, _: f"{v:.0%}"),
            (axes[1], "auroc_entropy", "AUROC spotting never-seen (higher is better)",
             lambda v, _: f"{v:.2f}")):
        mean = [s[key]["mean"] for s in size]
        ax.fill_between(ks, [s[key]["min"] for s in size], [s[key]["max"] for s in size],
                        color=plots.SERIES[1], alpha=0.15, lw=0)
        ax.plot(ks, mean, color=plots.SERIES[1], marker="o", ms=4)
        ax.set_xticks(ks)
        ax.set_xlabel("networks in the ensemble")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt))
        ax.set_title(title, fontsize=11)
    fig.tight_layout(w_pad=2.5)
    plots.save(fig, out, "t3_size", animate)


def _t3_votes(X: np.ndarray, votes: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, len(votes), figsize=(3.1 * len(votes), 4.4))
    for ax, v in zip(np.atleast_1d(axes), votes, strict=True):
        ax.imshow(X[v["index"]].reshape(28, 28), cmap="gray_r")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"really: {v['class']}", fontsize=10, color=plots.TEXT)
        pc = lambda p: ">99%" if p >= 0.995 else f"{p:.0%}"  # noqa: E731 - never a rounded 100%
        lines = [f"net {i + 1}: {c} {pc(p)}" for i, (c, p) in enumerate(v["nets"])]
        lines.append(f"together: {v['top']} {v['top_p']:.0%}")
        ax.set_xlabel("\n".join(lines), fontsize=8.5, color=plots.TEXT_2, loc="left")
    low = min(p for v in votes for _, p in v["nets"][:1])
    fig.suptitle(f"Net 1 is at least {low:.0%} sure; the five together are not", x=0.02, ha="left",
                 fontsize=12, fontweight="semibold", color=plots.TEXT)
    fig.tight_layout()
    plots.save(fig, out, "t3_votes", animate=False)


def topic3(out: Path = Path("docs"), seeds=range(25), size: int = 5, sizes=range(1, 11),
           animate: bool = True) -> dict:
    plots.style()
    s = data.splits()
    (Xs, ys), Xu, yu = s["test_seen"], s["test_unseen"][0], s["test_unseen"][1]
    seeds = list(seeds)
    S, U = ensemble.probs(seeds, Xs), ensemble.probs(seeds, Xu)
    single = [_scores(S[i:i + 1], U[i:i + 1], ys) for i in range(len(seeds))]
    ens_groups = ensemble.groups(len(seeds), size)
    ens = [_scores(S[list(g)], U[list(g)], ys) for g in ens_groups]
    per = []
    for g, e in zip(ens_groups, ens, strict=True):
        members = [single[i]["auroc_entropy"] for i in g]
        per.append({"seeds": [seeds[i] for i in g], "auroc_entropy": e["auroc_entropy"],
                    "member_mean": float(np.mean(members)), "member_best": max(members),
                    "share_sure_unseen": e["share_sure_unseen"],
                    "member_share_mean": float(np.mean([single[i]["share_sure_unseen"]
                                                        for i in g]))})
    size_rows = []
    for k in sizes:
        rows = [_scores(S[list(g)], U[list(g)], ys) for g in ensemble.groups(len(seeds), k)]
        size_rows.append({"k": k, **{m: _summary([r[m] for r in rows])
                                     for m in ("share_sure_unseen", "auroc_entropy", "seen_acc")}})
    g0 = list(ens_groups[0])
    one, avg = U[0], ensemble.average(U[g0])
    # net 1's 100 most confident never-seen items; of those, the 3 the ensemble is least sure about
    sure = np.argsort(-one.max(1), kind="stable")[:100]
    pick = sure[np.argsort(avg[sure].max(1), kind="stable")[:3]]
    votes = [{"index": int(i), "class": data.CLASSES[yu[i]],
              "nets": [[data.CLASSES_SEEN[U[m, i].argmax()], float(U[m, i].max())] for m in g0],
              "top": data.CLASSES_SEEN[avg[i].argmax()], "top_p": float(avg[i].max())}
             for i in pick]
    Xt, yt = data.load(train=False)
    _t3_confidence(one.max(1), avg.max(1), out / "img", animate)
    _t3_size(size_rows, out / "img", animate)
    _t3_votes(Xt[~np.isin(yt, data.SEEN)], votes, out / "img")
    r = {"single": _collect(single), "ensemble": _collect(ens),
         "paired": {"beats_member_mean": sum(p["auroc_entropy"] > p["member_mean"] for p in per),
                    "beats_best_member": sum(p["auroc_entropy"] > p["member_best"] for p in per),
                    "fewer_sure_than_member_mean": sum(p["share_sure_unseen"]
                                                       < p["member_share_mean"] for p in per),
                    "per_ensemble": per},
         "size": size_rows, "votes": votes, "ensemble_size": size}
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t3.json").write_text(json.dumps(r, indent=1) + "\n")
    return r


METHOD_LABELS = {"plain": "1 network", "dropout_off": "1 dropout network, dropout off",
                 "mc_dropout": "1 dropout network, 5 passes", "ensemble": "5 networks"}


def _dots(methods: dict, labels: dict, highlight, panels, out: Path, name: str,
          animate: bool) -> None:
    """Dot (mean) and bar (range) per method; panels: (key, title, formatter, tick step)."""
    names = list(labels)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 3.4), sharey=True)
    for ax, (key, title, fmt, step) in zip(axes, panels, strict=True):
        for i, n in enumerate(names):
            m = methods[n][key]
            color = plots.SERIES[1] if n in highlight else plots.MUTED
            ax.plot([m["min"], m["max"]], [i, i], color=color, lw=2.5, alpha=0.45,
                    solid_capstyle="round")
            ax.plot([m["mean"]], [i], "o", color=color, ms=8)
        ax.xaxis.set_major_locator(plt.MultipleLocator(step))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt))
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(names)), [labels[n] for n in names])
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=2.5)
    plots.save(fig, out, name, animate)


def _pct(v, _):
    return f"{v:.0%}"


def _two(v, _):
    return f"{v:.2f}"


SURE_PANEL = ("share_sure_unseen", "Never-seen ≥ 90% sure (lower better)", _pct, 0.1)
AUROC_PANEL = ("auroc_entropy", "AUROC, never-seen (higher better)", _two, 0.02)


def _t4_methods(methods: dict, out: Path, animate: bool) -> None:
    _dots(methods, METHOD_LABELS, ("mc_dropout", "ensemble"), (SURE_PANEL, AUROC_PANEL), out,
          "t4_methods", animate)


def _t4_passes(passes: list[dict], ens: dict, out: Path, animate: bool) -> None:
    Ts = [p["T"] for p in passes]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, key, title, fmt in (
            (axes[0], "share_sure_unseen", "Never-seen items ≥ 90% sure", lambda v, _: f"{v:.0%}"),
            (axes[1], "auroc_entropy", "AUROC spotting never-seen", lambda v, _: f"{v:.2f}")):
        ax.fill_between(Ts, [p[key]["min"] for p in passes], [p[key]["max"] for p in passes],
                        color=plots.SERIES[0], alpha=0.15, lw=0)
        ax.plot(Ts, [p[key]["mean"] for p in passes], color=plots.SERIES[0], marker="o", ms=4,
                label="1 dropout network, T passes")
        ax.axhline(ens[key]["mean"], color=plots.SERIES[1], lw=1.5, ls="--",
                   label="5 networks (mean)")
        ax.set_xscale("log")
        ax.set_xticks(Ts, [str(t) for t in Ts])
        ax.minorticks_off()
        ax.set_xlabel("dropout passes T")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt))
        ax.set_title(title, fontsize=11)
    axes[1].legend(loc="lower right")
    fig.tight_layout(w_pad=2.5)
    plots.save(fig, out, "t4_passes", animate)


def topic4(out: Path = Path("docs"), seeds=range(5), plain_seeds=range(25), ens_size: int = 5,
           T: int = 5, Ts=(1, 2, 3, 5, 10, 20, 50), animate: bool = True) -> dict:
    plots.style()
    s = data.splits()
    (Xs, ys), Xu = s["test_seen"], s["test_unseen"][0]
    rate = train.DROPOUT["rate"]
    plain_seeds = list(plain_seeds)
    S, U = ensemble.probs(plain_seeds, Xs), ensemble.probs(plain_seeds, Xu)
    plain = [_scores(S[i:i + 1], U[i:i + 1], ys) for i in range(len(plain_seeds))]
    ens = [_scores(S[list(g)], U[list(g)], ys) for g in ensemble.groups(len(plain_seeds), ens_size)]
    off, mc, curve = [], [], {t: [] for t in Ts}
    for seed in seeds:
        p = train.get(seed, dropout=rate)
        off.append(_scores(mlp.predict_proba(p, Xs)[None], mlp.predict_proba(p, Xu)[None], ys))
        n = max(max(Ts), T)
        Ms = mcdropout.passes(p, Xs, rate, n, seed)  # nested: the first t passes are the same
        Mu = mcdropout.passes(p, Xu, rate, n, seed + 500)
        mc.append(_scores(Ms[:T], Mu[:T], ys))
        for t in Ts:
            curve[t].append(_scores(Ms[:t], Mu[:t], ys))
    methods = {"plain": _collect(plain), "dropout_off": _collect(off), "mc_dropout": _collect(mc),
               "ensemble": _collect(ens)}
    passes = [{"T": t, **{k: _summary([r[k] for r in curve[t]])
                          for k in ("share_sure_unseen", "auroc_entropy")}} for t in Ts]
    _t4_methods(methods, out / "img", animate)
    _t4_passes(passes, methods["ensemble"], out / "img", animate)
    e_plain = train.SETTINGS["epochs"]
    r = {"dropout": dict(train.DROPOUT), "T": T, "methods": methods, "passes": passes,
         "cost": {"plain": {"train_epochs": e_plain, "test_passes": 1},
                  "dropout_off": {"train_epochs": train.DROPOUT["epochs"], "test_passes": 1},
                  "mc_dropout": {"train_epochs": train.DROPOUT["epochs"], "test_passes": T},
                  "ensemble": {"train_epochs": ens_size * e_plain, "test_passes": ens_size}}}
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t4.json").write_text(json.dumps(r, indent=1) + "\n")
    return r


T_LABELS = {"plain": "1 network", "plain_T": "1 network + T", "ensemble": "5 networks",
            "ensemble_T": "5 networks + T"}


def _t5_reliability(rel: dict, out: Path, animate: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, key, title in ((axes[0], "plain", "1 network (seed 0)"),
                           (axes[1], "ensemble", "5 networks (seeds 0–4)")):
        ax.plot([0, 1], [0, 1], color=plots.MUTED, lw=1, ls="--", label="perfectly calibrated")
        for tag, color, label in (("", plots.MUTED, "before"), ("_T", plots.SERIES[0], "after T")):
            r = rel[key + tag]
            ok = np.array(r["count"]) >= 20  # bins with too few items are noise
            ax.plot(np.array(r["conf"])[ok], np.array(r["acc"])[ok], marker="o", ms=4, color=color,
                    lw=2 if tag else 1.5, label=f"{label} (ECE {r['ece']:.1%})")
        ax.set_xlim(0.2, 1)
        ax.set_ylim(0.2, 1)
        ax.set_xlabel("how sure it says it is")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(_pct))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(_pct))
        ax.set_title(title, fontsize=11)
        ax.legend(loc="upper left", fontsize=9)
    axes[0].set_ylabel("how often it is right")
    fig.tight_layout(w_pad=2)
    plots.save(fig, out, "t5_reliability", animate)


def topic5(out: Path = Path("docs"), seeds=range(25), ens_size: int = 5,
           animate: bool = True) -> dict:
    """Temperature fitted on seen validation, per net and per ensemble; scored before and after."""
    plots.style()
    s = data.splits()
    (Xv, yv), (Xs, ys), Xu = s["val"], s["test_seen"], s["test_unseen"][0]
    seeds = list(seeds)
    Z = {k: np.stack([mlp.forward(train.get(sd), X) for sd in seeds])
         for k, X in (("v", Xv), ("s", Xs), ("u", Xu))}

    def score(zv, zs, zu, T):
        Ps, Pu = temperature.scale(zs, T), temperature.scale(zu, T)
        return {**_scores(Ps[None], Pu[None], ys), "seen_ece": metrics.ece(Ps, ys),
                "share_sure_seen": metrics.share_sure(Ps),
                "val_logloss": metrics.log_loss(temperature.scale(zv, T), yv), "T": T}

    rows = {k: [] for k in T_LABELS}
    rel = {}
    for i in range(len(seeds)):
        zv, zs, zu = Z["v"][i], Z["s"][i], Z["u"][i]
        T = temperature.fit(zv, yv)
        rows["plain"].append(score(zv, zs, zu, 1.0))
        rows["plain_T"].append(score(zv, zs, zu, T))
        if i == 0:
            rel["plain"], rel["plain_T"] = (metrics.reliability(temperature.scale(zs, t), ys)
                                            for t in (1.0, T))
    for j, g in enumerate(ensemble.groups(len(seeds), ens_size)):
        zv, zs, zu = (temperature.ens_logits(np.stack([mlp.softmax(z) for z in Z[k][list(g)]]))
                      for k in "vsu")
        T = temperature.fit(zv, yv)
        rows["ensemble"].append(score(zv, zs, zu, 1.0))
        rows["ensemble_T"].append(score(zv, zs, zu, T))
        if j == 0:
            rel["ensemble"], rel["ensemble_T"] = (metrics.reliability(temperature.scale(zs, t), ys)
                                                  for t in (1.0, T))
    for k, r in rel.items():
        src = rows[k][0]
        rel[k] = {"ece": src["seen_ece"], **{f: [None if np.isnan(v) else float(v) for v in r[f]]
                                             for f in ("conf", "acc")},
                  "count": r["count"].tolist()}
    T_sum = {k: _summary([r.pop("T") for r in rows[k + "_T"]]) for k in ("plain", "ensemble")}
    for k in ("plain", "ensemble"):
        for r in rows[k]:
            r.pop("T")
    methods = {k: _collect(v) for k, v in rows.items()}
    _t5_reliability(rel, out / "img", animate)
    _dots(methods, T_LABELS, ("plain_T", "ensemble_T"),
          (("seen_ece", "Seen calibration error (lower better)", lambda v, _: f"{v:.1%}", 0.01),
           SURE_PANEL, AUROC_PANEL), out / "img", "t5_effect", animate)
    r = {"T": T_sum, "methods": methods, "reliability": rel}
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t5.json").write_text(json.dumps(r, indent=1) + "\n")
    return r


IDK_LABELS = {"plain": "1 network", "plain_T": "1 network + T",
              "mc_dropout": "1 dropout network, 5 passes", "ensemble": "5 networks",
              "ensemble_T": "5 networks + T"}


def _t6_curve(curves: dict, points: dict, out: Path, animate: bool) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for ax, key, title in ((axes[0], "risk", "Mistakes among answered seen pictures"),
                           (axes[1], "caught", "Never-seen pictures caught")):
        # + T lines sit on top of their untempered ones (T barely reorders entropy): left out
        for name, color in (("plain", plots.SERIES[0]), ("mc_dropout", plots.SERIES[2]),
                            ("ensemble", plots.SERIES[1])):
            c = curves[name]
            ax.plot(c["coverage"], c[key], color=color, lw=1.8, label=IDK_LABELS[name])
            ax.plot([points[name]["coverage"]], [points[name][key]], "o", color=color, ms=6)
        ax.set_xlim(0.5, 1)
        ax.set_xlabel("share of seen pictures answered")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(_pct))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(_pct))
        ax.set_title(title, fontsize=11)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout(w_pad=2.5)
    plots.save(fig, out, "t6_curve", animate)


def topic6(out: Path = Path("docs"), seeds=range(25), drop_seeds=range(5), ens_size: int = 5,
           animate: bool = True) -> dict:
    """Each method says "I don't know" above the entropy that 95% of seen validation falls under."""
    plots.style()
    s = data.splits()
    (Xv, yv), (Xs, ys), Xu = s["val"], s["test_seen"], s["test_unseen"][0]
    seeds = list(seeds)
    Z = {k: np.stack([mlp.forward(train.get(sd), X) for sd in seeds])
         for k, X in (("v", Xv), ("s", Xs), ("u", Xu))}
    rows = {k: [] for k in IDK_LABELS}
    curves, points = {}, {}

    def add(name, Pv, Ps, Pu):
        Hs, Hu = metrics.entropy(Ps), metrics.entropy(Pu)
        tau = abstain.threshold(metrics.entropy(Pv))  # seen validation only
        r = {**abstain.scores(Hs, Ps.argmax(1) == ys, Hu, tau), "tau": tau}
        rows[name].append(r)
        if name not in curves:  # first net / group per method
            curves[name] = abstain.curve(Hs, Ps.argmax(1) == ys, Hu)
            points[name] = r

    for i in range(len(seeds)):
        zv, zs, zu = Z["v"][i], Z["s"][i], Z["u"][i]
        add("plain", *(mlp.softmax(z) for z in (zv, zs, zu)))
        T = temperature.fit(zv, yv)
        add("plain_T", *(temperature.scale(z, T) for z in (zv, zs, zu)))
    rate = train.DROPOUT["rate"]
    for sd in drop_seeds:
        p = train.get(sd, dropout=rate)
        add("mc_dropout", *(ensemble.average(mcdropout.passes(p, X, rate, 5, sd + off))
                            for X, off in ((Xv, 1000), (Xs, 0), (Xu, 500))))
    for g in ensemble.groups(len(seeds), ens_size):
        L = [temperature.ens_logits(np.stack([mlp.softmax(z) for z in Z[k][list(g)]]))
             for k in "vsu"]
        add("ensemble", *(mlp.softmax(z) for z in L))
        T = temperature.fit(L[0], yv)
        add("ensemble_T", *(temperature.scale(z, T) for z in L))
    methods = {k: _collect(v) for k, v in rows.items()}
    _dots(methods, IDK_LABELS, ("ensemble", "ensemble_T"),
          (("coverage", "Seen answered (higher better)", lambda v, _: f"{v:.1%}", 0.005),
           ("risk", "Mistakes among answered (lower better)", _pct, 0.02),
           ("caught", "Never-seen caught (higher better)", _pct, 0.1)),
          out / "img", "t6_methods", animate)
    _t6_curve(curves, points, out / "img", animate)
    r = {"rule": "answer when entropy <= the 95th percentile of seen-validation entropy",
         "methods": methods}
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t6.json").write_text(json.dumps(r, indent=1) + "\n")
    return r
