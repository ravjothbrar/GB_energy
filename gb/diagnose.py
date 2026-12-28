"""After-the-fact checks on the final test. These explain the result; they were not planned in advance."""
import json

import pandas as pd

from .config import DATASET, RESULTS
from .experiment import bootstrap


def main():
    price = pd.read_parquet(DATASET, columns=["y_price"]).y_price
    d = pd.read_parquet(RESULTS / "test_predictions.parquet")
    d = d[[c for c in d if "|price|" in c or c == "actual|price"]].dropna().astype(float)
    y = d.pop("actual|price")
    kinds = list(dict.fromkeys(c.split("|")[0] for c in d))
    group = lambda f, k: f[[c for c in f if c.startswith(k + "|")]]
    err = d.sub(y, axis=0).abs()
    extreme = y > y.quantile(0.95)
    out = {
        "monthly_mean_price": {f"{k:%Y-%m}": round(v, 1) for k, v in price.tz_localize(None).resample("MS").mean().items()},
        "bias": {k: float(group(d, k).mean(axis=1).sub(y).mean()) for k in kinds},
        "mae_by_month": {k: {str(m): round(v, 1) for m, v in group(err, k).mean(axis=1).groupby(err.index.strftime("%Y-%m")).mean().items()} for k in kinds},
        "extreme": {"line": float(y.quantile(0.95)), "rows": int(extreme.sum()), "days": int(y[extreme].index.floor("D").nunique()),
                    "mae": {k: float(group(err, k)[extreme].to_numpy().mean()) for k in kinds}},
        "minus_yesterday": {},
    }
    e = group(err, "naive_day")
    for k in ["joint", "separate"]:
        out["minus_yesterday"][k] = [float(group(err, k).to_numpy().mean() - e.to_numpy().mean()), *bootstrap(group(err, k), e)]
    lo, hi = bootstrap(group(err, "joint")[extreme], group(err, "separate")[extreme])
    out["extreme"]["joint_minus_separate"] = [out["extreme"]["mae"]["joint"] - out["extreme"]["mae"]["separate"], lo, hi]
    (RESULTS / "test_diagnosis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
