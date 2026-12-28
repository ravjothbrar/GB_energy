"""Checks that no model can see the future."""
import numpy as np
import pandas as pd
import pytest

from gb import config, dataset, models, splits
from gb.experiment import bootstrap, score

T0, HALF = pd.Timestamp("2025-03-10", tz="UTC"), pd.Timedelta(minutes=30)


def fake_inputs(change_from=None):
    """Made-up numbers, used only to test the code."""
    hist = pd.date_range("2025-02-20", "2025-03-14 23:30", freq="30min", tz="UTC")
    rng = np.random.default_rng(0)
    out = pd.DataFrame(rng.normal(size=(len(hist), 4)), hist, ["price", "demand", "wind", "solar"])
    if change_from is not None:
        out.loc[out.index >= change_from] += 1000
    grid = hist[hist >= "2025-03-05"]
    fc = pd.DataFrame(1.0, grid, ["fc_demand", "fc_demand_ts", "fc_wind", "fc_solar"])
    return dataset.add_inputs(out, fc)


def test_changing_the_future_does_not_change_inputs():
    a, b = fake_inputs(), fake_inputs(change_from=T0)
    day = slice(T0, T0 + 47 * HALF)
    pd.testing.assert_frame_equal(a.loc[day], b.loc[day])
    assert not a.loc[T0 + 48 * HALF:].equals(b.loc[T0 + 48 * HALF:])  # the test can detect a change


def test_solar_from_yesterday_is_not_used():
    y = T0 - pd.Timedelta(days=1)
    a, b = fake_inputs(), fake_inputs(change_from=y)
    assert a.loc[T0:T0 + 47 * HALF, "solar_lag2d"].equals(b.loc[T0:T0 + 47 * HALF, "solar_lag2d"])


def test_late_forecasts_are_dropped():
    df = pd.DataFrame({"publishTime": [T0 - HALF, T0, T0 + pd.Timedelta(seconds=1)]})
    assert len(dataset.published_in_time(df, pd.Series([T0] * 3))) == 2


def test_weather_was_forecast_two_days_before():
    """48 hours ahead is always before the midnight issue time, even for 23:30."""
    from gb.download import WEATHER
    assert WEATHER and all(v.endswith("_previous_day2") for v in WEATHER)


def test_periods_are_in_order_and_do_not_overlap():
    assert config.TRAIN[0] < config.TRAIN[1] < config.TUNE[0] < config.TUNE[1] < config.TEST[0] < config.TEST[1]


def test_scaling_uses_fitted_rows_only():
    X = pd.DataFrame({"x_a": np.arange(100.0)})
    Y = pd.DataFrame({"price": np.arange(100.0)})
    cfg = dict(width=4, layers=1, lr=1e-3, dropout=0, weight_decay=0, batch=50)
    m = models.Net(cfg, ["price"], 0).fit(X, Y, X + 1e6, Y + 1e6, epochs=1)
    assert m.x_mean["x_a"] == 49.5 and m.y_mean["price"] == 49.5


def test_faulty_wind_is_removed_not_filled():
    out = dataset.drop_faulty_wind(pd.Series([9.0, 9, 0, 9, 9]))
    assert out.isna().tolist() == [False, True, True, True, False]


def test_joint_trees_keep_targets_in_order():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 2)), columns=["a", "b"])
    Y = pd.DataFrame({"price": X.a * 10, "demand": X.b * 1000 + 5000, "wind": -X.a})
    cfg = dict(max_depth=3, learning_rate=0.1, min_child_weight=1, subsample=1.0)
    p = models.Trees(cfg, config.TARGETS, 0).fit(X, Y, rounds=100).predict(X)
    for k, t in enumerate(config.TARGETS):
        assert np.corrcoef(p[:, k], Y[t])[0, 1] > 0.9


def test_naive_uses_yesterdays_value():
    X = pd.DataFrame({"x_price_lag1d": [5.0], "x_price_lag7d": [7.0]})
    assert models.naive(X, "price", 1)[0] == 5 and models.naive(X, "price", 7)[0] == 7


def test_score_arithmetic():
    idx = pd.date_range("2026-07-01", periods=96, freq="30min", tz="UTC")
    d = {}
    for t in config.TARGETS:
        d[f"actual|{t}"] = np.r_[np.zeros(48), np.full(48, 100.0)]
        for m, e in dict(naive_day=5, naive_week=6, trees_separate=2, trees_joint=1, separate=3, joint=4).items():
            d[f"{m}|{t}|0"] = d[f"actual|{t}"] + e
    s = score(pd.DataFrame(d, idx), threshold=50)
    r = next(x for x in s["mae"] if (x["target"], x["slice"], x["model"]) == ("price", "price spikes", "joint"))
    assert r["mean"] == 4 and r["rows"] == 48
    assert s["joint_minus_separate"][0]["diff"] == pytest.approx(1)


def test_interval_includes_seed_luck():
    """Same average error, but seeds disagree wildly: the interval must include zero."""
    idx = pd.date_range("2026-07-01", periods=480, freq="30min", tz="UTC")
    joint = pd.DataFrame([[1.0, 9.0, 2.0]] * 480, idx)
    separate = pd.DataFrame([[8.0, 2.0, 3.0]] * 480, idx)
    lo, hi = bootstrap(joint, separate, n=500)
    assert lo < 0 < hi


needs_data = pytest.mark.skipif(not config.DATASET.exists(), reason="run `python run.py` first")


@needs_data
def test_real_lags_match_real_history():
    df = pd.read_parquet(config.DATASET)
    before_test = df[df.index < config.TEST[0]]
    for t in config.TARGETS:
        pd.testing.assert_series_equal(before_test[f"x_{t}_lag1d"].iloc[48:], before_test[f"y_{t}"].shift(48).iloc[48:],
                                       check_names=False, check_freq=False)


@needs_data
def test_no_input_is_a_copy_of_the_answer():
    X, Y = splits.load_train()
    for t in config.TARGETS:
        assert X.corrwith(Y[t]).abs().max() < 0.995


@needs_data
def test_spike_threshold_ignores_later_data():
    price = splits.load_train()[1].price
    assert price.index.max() < pd.Timestamp(config.TUNE[0], tz="UTC")
    assert splits.spike_threshold(price) == price.quantile(config.SPIKE_QUANTILE)
