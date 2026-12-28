"""Build the dashboard and the README chart from saved results. No number is typed in by hand."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import DATASET, N_CONFIGS, RESULTS, ROOT, SEEDS, TARGETS, TEST, TRAIN, TUNE

MODELS = {"naive_day": "Yesterday", "naive_week": "Last week", "trees_separate": "Separate XGBoost",
          "trees_joint": "Joint XGBoost", "separate": "Separate nets", "joint": "Joint net"}
COLOURS = {"naive_day": "#9A9A9A", "naive_week": "#9A9A9A", "trees_separate": "#B87400", "trees_joint": "#A23BB5",
           "separate": "#3B6FD6", "joint": "#0F8F73"}


def stage():
    return "test" if (RESULTS / "test_scores.json").exists() else "tune"


def has_weather():
    return any(c.startswith("x_wx_") for c in pd.read_parquet(DATASET).columns)


def span(period):
    return " – ".join(f"{pd.Timestamp(d):%b %Y}" for d in period)


def dashboard():
    st = stage()
    pred = pd.read_parquet(RESULTS / f"{st}_predictions.parquet")
    values = {}
    for t in TARGETS:
        values[t] = {}
        for m in ["actual", *MODELS]:
            cols = [f"actual|{t}"] if m == "actual" else [c for c in pred if c.startswith(f"{m}|{t}|")]
            s = pred[cols].mean(axis=1).astype(float).round(1 if t == "price" else 0)
            values[t][m] = [None if pd.isna(v) else (v if t == "price" else int(v)) for v in s]
    data = pd.read_parquet(DATASET)
    gap = lambda c: f"{data[c].isna().mean() * 100:.1f}% gaps"
    wx = has_weather()
    period = TEST if st == "test" else TUNE
    price = pred["actual|price"]
    scores = json.loads((RESULTS / f"{st}_scores.json").read_text())
    spike_days = price[price > scores["threshold"]].index.floor("D").nunique()
    fit = "training + tuning" if st == "test" else "training"
    diag = json.loads((RESULTS / "test_diagnosis.json").read_text()) if st == "test" else None
    d = {
        "diagnosis": diag,
        "stage": st, "start": f"{period[0]}T00:00Z", "n": len(pred), "values": values,
        "scores": scores,
        "sources": [
            dict(name="Price (APX index)", status=gap("y_price"), ok=True),
            dict(name="Demand", status=gap("y_demand"), ok=True),
            dict(name="Wind", status=gap("y_wind"), ok=True),
            dict(name="Solar (input)", status=gap("x_solar_lag2d"), ok=True),
            dict(name="Demand forecast", status=gap("x_fc_demand_ts"), ok=True),
            dict(name="Wind forecast", status=gap("x_fc_wind"), ok=True),
            dict(name="Solar forecast", status=gap("x_fc_solar"), ok=True),
            dict(name="Open-Meteo weather", status="in use" if wx else "NOT USED: request limit", ok=wx),
        ],
        "setup": [["Trained on", span(TRAIN)], ["Tuned on", span(TUNE)],
                  ["Final test", span(TEST)], ["Test status", "scored once" if st == "test" else "locked"],
                  ["Issued", "00:00 UTC daily"], ["Forecasts", "next 48 half-hours"],
                  ["Settings tried", f"{N_CONFIGS} per model"], ["Seeds", str(len(SEEDS))],
                  ["Inputs", str(data.filter(regex="^x_").shape[1])]],
        "method": [
            "Each midnight (UTC), every model forecasts price, demand and wind for the next 48 half-hours.",
            "Models see only past values and " + ("weather and " if wx else "") + "grid forecasts made before midnight.",
            f"Joint and separate versions get the same inputs, settings search and seeds. XGBoost repeats the comparison with a different kind of model. All were fitted on the {fit} period.",
        ],
        "limits": [
            ["Fewer independent examples than it seems", "Neighbouring half-hours and days are alike, so there is much less evidence than the number of half-hours suggests. The ranges resample whole days, and the random seeds, to allow for this."],
            ["Most “spikes” are ordinary high prices", f"The spike line is fixed from the training period, and prices have drifted up since. It was crossed on {spike_days} of {len(pred) // 48} days here, so this is mostly a test of high prices, not rare extremes."],
            ["The test does not show why joint did better on price", "The joint and separate nets ended up with different settings from the same search. The gain could come from shared learning, from those settings, or from the joint net simply being less wrong about the price rise."],
            ["No December to February in the final test", "The final test runs from July to November 2026. A winter test could give a different answer."],
            ["The official forecasts do a lot of the work", "All models are given the grid operator’s own demand and wind forecasts, which leaves less for a joint model to discover."],
            ["Equal search is not identical freedom", "Separate nets choose their best settings per target. The joint net must choose one setting for all three, and is one network where the separate approach has three."],
            ["Wind means metered wind farms", "Small wind farms connected to local networks are not included."],
            ["Not a trading result", "By midnight much of the next day has already been traded. The price is an index of short-term trades, not the day-ahead auction."],
            ["Some publication times are assumed", "The price feed has no publish time, so I assume each day’s last prices are known shortly after midnight."],
        ],
        "credit": "Data: Elexon Insights (contains BMRS data © Elexon Limited)" + (", Open-Meteo.com (CC BY 4.0)" if wx else "") + ".",
    }
    if not wx:
        d["limits"].insert(0, ["No raw weather data yet", "Open-Meteo refused requests because of its daily limit. The models rely on the official wind, solar and demand forecasts instead."])
    blob = json.dumps(d, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    html = (ROOT / "dashboard/template.html").read_text().replace("__DATA__", blob)
    (ROOT / "dashboard/index.html").write_text(html)


def chart():
    st = stage()
    mae = pd.DataFrame(json.loads((RESULTS / f"{st}_scores.json").read_text())["mae"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)
    for r, sl in enumerate(["all", "price spikes"]):
        for c, t in enumerate(TARGETS):
            ax, d = axes[r, c], mae[(mae.target == t) & (mae.slice == sl)].set_index("model").loc[list(MODELS)[::-1]]
            ax.barh([MODELS[m] for m in d.index], d["mean"], height=.55, color=[COLOURS[m] for m in d.index])
            for i, (m, row) in enumerate(d.iterrows()):
                if row.seed_sd == row.seed_sd and row.seed_sd is not None:
                    ax.plot(row.seeds, [i] * len(row.seeds), "|", color="#111", ms=7, mew=.8)
                f = f"{row['mean']:.1f}" if t == "price" else f"{row['mean']:,.0f}"
                ax.text(max(row.seeds) + d["mean"].max() * .03, i, f, va="center", color="#222")
            ax.set_xlim(0, d["mean"].max() * 1.2)
            ax.set_xticks([])
            ax.tick_params(length=0)
            ax.spines[["top", "right", "bottom"]].set_visible(False)
            ax.set_title(f"{t.capitalize()} ({'£/MWh' if t == 'price' else 'MW'}), {'all half-hours' if r == 0 else 'price spikes only'}", loc="left", fontsize=9)
    label = "final test, Jul to Nov 2026" if st == "test" else "REHEARSAL on the tuning period, not the final test"
    fig.suptitle(f"Average forecast error (MAE), lower is better: {label}", x=.01, ha="left", fontsize=11)
    fig.text(.01, .01, "Small ticks show each of the 5 random seeds.", color="#555")
    fig.tight_layout(rect=(0, .03, 1, .98))
    fig.savefig(RESULTS / "comparison.png", dpi=180)


def main():
    dashboard()
    chart()
    print(f"Wrote dashboard/index.html and results/comparison.png ({stage()} period)")


if __name__ == "__main__":
    main()
