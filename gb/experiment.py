"""Tune on 2026 H1, then score the untouched test period once."""
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from .config import N_CONFIGS, RESULTS, SEEDS, TARGETS, TUNE_SEEDS
from .models import Net, Trees, configs, naive, sample_net, sample_trees
from .splits import load_test, load_train, load_tune, spike_threshold

WORKERS = 4
# Nets are the main comparison. Trees repeat it with a different kind of model.
KINDS = ["separate", "joint", "trees_separate", "trees_joint"]
FAMILIES = {"nets": ("joint", "separate"), "trees": ("trees_joint", "trees_separate")}


def pool():
    return ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"))


# ---------- tuning ----------
def tune_one(job):
    kind, targets, i, cfg = job
    (X, Y), (Xv, Yv) = load_train(), load_tune()
    if kind.startswith("trees"):
        m = Trees(cfg, targets, seed=0).fit(X, Y, Xv, Yv)
        return dict(kind=kind, targets=targets, i=i, cfg=cfg, length=int(m.model.best_iteration) + 1, score=m.score(Xv, Yv))
    # Average the learning curve over seeds, then take its lowest point: one lucky seed cannot win.
    curves = [Net(cfg, targets, s).fit(X, Y, Xv, Yv).curve for s in TUNE_SEEDS]
    mean = np.mean([c[:min(map(len, curves))] for c in curves], axis=0)
    return dict(kind=kind, targets=targets, i=i, cfg=cfg, length=int(mean.argmin()) + 1, score=float(mean.min()))


def tune():
    """Every kind of model tries the same number of settings. Kinds already tuned are kept."""
    path = RESULTS / "tuning.json"
    runs = json.loads(path.read_text())["runs"] if path.exists() else []
    runs = [r for r in runs if r["kind"] in KINDS]
    done = {r["kind"] for r in runs}
    jobs = []
    for kind in KINDS:
        if kind not in done:
            cfgs = configs(sample_trees if kind.startswith("trees") else sample_net, N_CONFIGS)
            groups = [TARGETS] if kind.endswith("joint") else [[t] for t in TARGETS]
            jobs += [(kind, g, i, c) for g in groups for i, c in enumerate(cfgs)]
    if not jobs:
        return
    with pool() as ex:
        runs += list(ex.map(tune_one, jobs))
    best = {}
    for r in runs:
        key = f"{r['kind']}:{'+'.join(r['targets'])}"
        if key not in best or r["score"] < best[key]["score"]:
            best[key] = r
    path.write_text(json.dumps({"best": best, "runs": runs}, indent=1))
    for k, r in best.items():
        print(f"{k:28s} score {r['score']:.4f}  length {r['length']:4d}  {r['cfg']}")


# ---------- final fit and prediction ----------
def fit_and_predict(job):
    """Rehearsal: fit on TRAIN, predict TUNE. Final: fit on TRAIN + TUNE, predict TEST."""
    stage, kind, targets, cfg, length, seed = job
    (X, Y), (Xv, Yv) = load_train(), load_tune()
    if stage == "test":
        X, Y = pd.concat([X, Xv]), pd.concat([Y, Yv])
        Xv, _ = load_test()  # inputs only; the answers are not used here
    if kind.startswith("trees"):
        return Trees(cfg, targets, seed).fit(X, Y, rounds=length).predict(Xv)
    return Net(cfg, targets, seed).fit(X, Y, epochs=length).predict(Xv)


def predict(stage):
    best = json.loads((RESULTS / "tuning.json").read_text())["best"]
    jobs = [(stage, r["kind"], r["targets"], r["cfg"], r["length"], s) for r in best.values() for s in SEEDS]
    with pool() as ex:
        preds = list(ex.map(fit_and_predict, jobs))
    X, Y = load_test() if stage == "test" else load_tune()
    out = {}
    for t in TARGETS:
        out[f"naive_day|{t}|0"], out[f"naive_week|{t}|0"] = naive(X, t, 1), naive(X, t, 7)
    for (_, kind, targets, _, _, seed), p in zip(jobs, preds):
        for k, t in enumerate(targets):
            out[f"{kind}|{t}|{seed}"] = p[:, k]
    return pd.DataFrame(out, index=X.index).join(Y.add_prefix("actual|"))


# ---------- scoring ----------
def bootstrap(joint, separate, n=5000, seed=0):
    """95% interval for MAE(joint) - MAE(separate). Inputs: absolute errors, one column per seed.

    Resamples whole days (hours in a day are not independent) AND the random seeds,
    so the interval covers both "different days" and "different training luck".
    """
    day = joint.index.floor("D")
    j, s = joint.groupby(day).sum().to_numpy(), separate.groupby(day).sum().to_numpy()
    count = joint.groupby(day).size().to_numpy()
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        d = rng.integers(0, len(count), len(count))
        a, b = (m[d].sum(0)[rng.integers(0, m.shape[1], m.shape[1])].mean() for m in (j, s))
        out.append((a - b) / count[d].sum())
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def score(df, threshold):
    """MAE per model, target and slice. Rows are used only if every model has a value."""
    out = {"threshold": threshold, "mae": [], "joint_minus_separate": []}
    models = ["naive_day", "naive_week", *KINDS]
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
            for family, (j, p) in FAMILIES.items():
                joint, sep = (err.filter(regex=rf"^{m}\|") for m in (j, p))
                lo, hi = bootstrap(joint, sep)
                out["joint_minus_separate"].append(dict(
                    target=t, slice=name, family=family, lo=lo, hi=hi,
                    diff=float(joint.to_numpy().mean() - sep.to_numpy().mean()),
                    seeds_joint_better=int(sum(a < b for a, b in zip(seeds[j], seeds[p])))))
    return out


def evaluate(stage):
    """stage = "tune" (rehearsal, repeatable) or "test" (scored once, then locked)."""
    path = RESULTS / f"{stage}_scores.json"
    if path.exists():
        print(f"{stage}: already scored, showing the saved result.")
    else:
        df = predict(stage)
        df.astype("float32").to_parquet(RESULTS / f"{stage}_predictions.parquet")
        path.write_text(json.dumps(score(df, spike_threshold(load_train()[1].price)), indent=1))
    s = json.loads(path.read_text())
    print(pd.DataFrame(s["mae"]).drop(columns="seeds").round(2).to_string())
    print(pd.DataFrame(s["joint_minus_separate"]).round(3).to_string())
