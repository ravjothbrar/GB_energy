"""Tune on 2026 H1, then score the untouched test period once."""
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from .config import N_CONFIGS, RESULTS, SEEDS, TARGETS
from .models import Net, configs, fit_lgbm, naive, sample_lgbm, sample_net
from .splits import load_test, load_train, load_tune, spike_threshold

WORKERS = 4


def pool():
    return ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"))


# ---------- tuning ----------
def tune_one(job):
    kind, targets, i, cfg = job
    (X, Y), (Xv, Yv) = load_train(), load_tune()
    if kind == "lgbm":
        t = targets[0]
        m = fit_lgbm(cfg, X, Y[t], Xv, Yv[t])
        return dict(kind=kind, targets=targets, i=i, cfg=cfg, length=int(m.best_iteration_),
                    score=float((Yv[t] - m.predict(Xv)).abs().mean() / Y[t].std()))
    m = Net(cfg, targets, seed=0).fit(X, Y, Xv, Yv)
    return dict(kind=kind, targets=targets, i=i, cfg=cfg, length=m.best_epoch, score=m.best_score)


def tune():
    nets, trees = configs(sample_net, N_CONFIGS), configs(sample_lgbm, N_CONFIGS)
    jobs = [("lgbm", [t], i, c) for t in TARGETS for i, c in enumerate(trees)]
    jobs += [("separate", [t], i, c) for t in TARGETS for i, c in enumerate(nets)]
    jobs += [("joint", TARGETS, i, c) for i, c in enumerate(nets)]
    with pool() as ex:
        runs = list(ex.map(tune_one, jobs))
    best = {}
    for r in runs:
        key = f"{r['kind']}:{'+'.join(r['targets'])}"
        if key not in best or r["score"] < best[key]["score"]:
            best[key] = r
    (RESULTS / "tuning.json").write_text(json.dumps({"best": best, "runs": runs}, indent=1))
    for k, r in best.items():
        print(f"{k:28s} score {r['score']:.4f}  length {r['length']:4d}  {r['cfg']}")


# ---------- final fit and prediction ----------
def final_one(job):
    kind, targets, cfg, length, seed = job
    (X, Y), (Xv, Yv) = load_train(), load_tune()
    X, Y = pd.concat([X, Xv]), pd.concat([Y, Yv])
    Xt, _ = load_test()  # inputs only; the answers are not used here
    if kind == "lgbm":
        return fit_lgbm(cfg, X, Y[targets[0]], rounds=length, seed=seed).predict(Xt)[:, None]
    return Net(cfg, targets, seed).fit(X, Y, epochs=length).predict(Xt)


def predict_test():
    best = json.loads((RESULTS / "tuning.json").read_text())["best"]
    jobs = [(r["kind"], r["targets"], r["cfg"], r["length"], s) for r in best.values() for s in SEEDS]
    with pool() as ex:
        preds = list(ex.map(final_one, jobs))
    Xt, Yt = load_test()
    out = {}
    for t in TARGETS:
        out[f"naive_day|{t}|0"], out[f"naive_week|{t}|0"] = naive(Xt, t, 1), naive(Xt, t, 7)
    for (kind, targets, _, _, seed), p in zip(jobs, preds):
        for k, t in enumerate(targets):
            out[f"{kind}|{t}|{seed}"] = p[:, k]
    df = pd.DataFrame(out, index=Xt.index).join(Yt.add_prefix("actual|"))
    df.to_parquet(RESULTS / "test_predictions.parquet")


# ---------- scoring ----------
def block_bootstrap(diff, n=5000, seed=0):
    """95% interval for a mean difference, resampling whole days (hours in a day are not independent)."""
    diff = diff.dropna()
    g = diff.groupby(diff.index.floor("D"))
    total, count = g.sum().to_numpy(), g.count().to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(total), (n, len(total)))
    return [float(v) for v in np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])]


def score(df, threshold):
    """MAE per model, target and slice. Rows are used only if every model has a value."""
    out = {"threshold": threshold, "mae": [], "joint_minus_separate": []}
    models = ["naive_day", "naive_week", "lgbm", "separate", "joint"]
    for t in TARGETS:
        d = df[[c for c in df if c.split("|")[1] == t]].dropna()
        spike = df["actual|price"].reindex(d.index) > threshold
        for name, rows in [("all", d), ("price spikes", d[spike])]:
            err = rows.drop(columns=f"actual|{t}").sub(rows[f"actual|{t}"], axis=0).abs()
            seeds = {m: [float(err[c].mean()) for c in err if c.startswith(m + "|")] for m in models}
            for m, v in seeds.items():
                out["mae"].append(dict(target=t, slice=name, model=m, mean=float(np.mean(v)),
                                       seed_sd=float(np.std(v, ddof=1)) if len(v) > 1 else None, seeds=v,
                                       rows=len(rows), days=int(rows.index.floor("D").nunique())))
            joint, sep = (err.filter(regex=rf"^{m}\|").mean(axis=1) for m in ("joint", "separate"))
            lo, hi = block_bootstrap(joint - sep)
            out["joint_minus_separate"].append(dict(target=t, slice=name, diff=float((joint - sep).mean()),
                                                    lo=lo, hi=hi, seeds_joint_better=int(sum(
                                                        a < b for a, b in zip(seeds["joint"], seeds["separate"])))))
    return out


def final():
    path = RESULTS / "test_scores.json"
    if path.exists():
        print("Test already scored; not scoring again. Showing the saved result.")
    else:
        predict_test()
        s = score(pd.read_parquet(RESULTS / "test_predictions.parquet"), spike_threshold(load_train()[1].price))
        path.write_text(json.dumps(s, indent=1))
    s = json.loads(path.read_text())
    print(pd.DataFrame(s["mae"]).drop(columns="seeds").round(2).to_string())
    print(pd.DataFrame(s["joint_minus_separate"]).round(3).to_string())
