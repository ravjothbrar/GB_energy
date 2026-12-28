"""Turn raw files into one table: a row per half-hour, holding inputs known at issue time.

A row belongs to forecast day D (UTC). Its forecast is issued at D 00:00 UTC.
RULE: an input may only use a value that had been published by then.
"""
import gzip
import json

import numpy as np
import pandas as pd

from .config import DATASET, HISTORY_START, PLACES, RAW, TEST, TRAIN
from .download import WEATHER, weather_available

HALF_HOUR = pd.Timedelta(minutes=30)


def read(folder):
    rows = []
    for f in sorted((RAW / folder).glob("*.json.gz")):
        j = json.loads(gzip.decompress(f.read_bytes()))
        rows += [r | {"file": f.name[:10]} for r in (j["data"] if isinstance(j, dict) else j)]
    df = pd.DataFrame(rows)
    for c in ("startTime", "publishTime"):
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True)
    return df


def series(df, col, grid):
    return df.drop_duplicates("startTime", keep="last").set_index("startTime")[col].astype(float).reindex(grid)


def drop_faulty_wind(wind):
    """The whole GB fleet never makes exactly 0 MW: those are meter faults. Drop them and both neighbours."""
    bad = wind == 0
    return wind.mask(bad | bad.shift(1, fill_value=False) | bad.shift(-1, fill_value=False))


def load_outturns():
    """What actually happened, half-hour by half-hour. Gaps stay as NaN; nothing is filled in."""
    grid = pd.date_range(HISTORY_START, pd.Timestamp(TEST[1]) + pd.Timedelta(hours=23.5), freq="30min", tz="UTC")
    price = read("price")
    price = price[(price.dataProvider == "APXMIDP") & (price.volume > 0)]  # zero volume = no trades, so no price
    solar = read("solar")
    solar = solar[solar.psrType == "Solar"]
    return pd.DataFrame({
        "price": series(price, "price", grid),
        "demand": series(read("demand"), "initialDemandOutturn", grid),
        "wind": drop_faulty_wind(series(read("wind"), "generation", grid)),
        "solar": series(solar, "quantity", grid),
    })


def published_in_time(df, day):
    """Keep only forecasts published at or before 00:00 UTC of the day they are used for."""
    return df[df.publishTime <= day]


def load_forecasts(grid):
    out = pd.DataFrame(index=grid)
    for folder, cols, hourly in [
        ("windfc", {"generation": "fc_wind"}, True),
        ("demandfc", {"nationalDemand": "fc_demand", "transmissionSystemDemand": "fc_demand_ts"}, False),
    ]:
        df = read(folder)
        day = pd.to_datetime(df.file, utc=True)
        df = published_in_time(df, day)
        day = day[df.index]
        # keep each file's own day (plus the next midnight, needed to interpolate hourly values)
        last = day + pd.Timedelta(hours=24 if hourly else 23.5)
        df = df[(df.startTime >= day) & (df.startTime <= last)].assign(day=day)
        for src, name in cols.items():
            wide = df.pivot_table(index="day", columns=(df.startTime - df.day) / HALF_HOUR, values=src, aggfunc="last")
            wide = wide.reindex(columns=np.arange(49.0))
            if hourly:
                wide = wide.interpolate(axis=1, limit=1, limit_area="inside")
            s = wide.loc[:, :47.0].stack()
            s.index = [d + k * HALF_HOUR for d, k in s.index]
            out[name] = s.reindex(grid)
    da = read("dayahead")
    da = published_in_time(da, da.startTime.dt.floor("D"))
    for kind, name in [("Solar", "fc_solar"), ("Wind Onshore", "fc_wind_on"), ("Wind Offshore", "fc_wind_off")]:
        out[name] = series(da[da.psrType == kind].sort_values("publishTime"), "quantity", grid)
    return out


def load_weather(grid):
    out = pd.DataFrame(index=grid)
    if weather_available():
        for place, _, _ in PLACES:
            h = json.loads(gzip.decompress((RAW / f"weather/{place}.json.gz").read_bytes()))["hourly"]
            idx = pd.to_datetime(h["time"], utc=True)
            for v in WEATHER:
                s = pd.Series(h[v], index=idx, dtype=float)
                out[f"wx_{place}_{v.split('_')[0]}"] = s.reindex(grid).interpolate(limit=1)
    return out


def add_inputs(outturn, forecasts):
    """Build model inputs. `outturn` lags are whole days, so each is finished by issue time."""
    grid = forecasts.index
    day = grid.floor("D")
    X = forecasts.copy()
    X["fc_residual"] = X.fc_demand_ts - X.fc_wind - X.fc_solar  # demand left for gas, imports etc.
    for c in ["fc_residual", "fc_wind"]:
        g = X[c].groupby(day)
        X[f"{c}_daymax"], X[f"{c}_daymin"] = g.transform("max"), g.transform("min")
    for t in ["price", "demand", "wind"]:
        s = outturn[t]
        for lag in (1, 2, 7):
            X[f"{t}_lag{lag}d"] = s.reindex(grid - pd.Timedelta(days=lag)).to_numpy()
        daily = s.groupby(s.index.floor("D")).agg(["mean", "max", "min"])
        for stat in daily:
            X[f"{t}_yday_{stat}"] = daily[stat].reindex(day - pd.Timedelta(days=1)).to_numpy()
        # mean of yesterday's last three hours: the freshest level known at issue
        late = s[s.index.hour >= 21].groupby(s[s.index.hour >= 21].index.floor("D")).mean()
        X[f"{t}_yday_last3h"] = late.reindex(day - pd.Timedelta(days=1)).to_numpy()
    # Solar outturn is published more than an hour late, so use the day before yesterday.
    X["solar_lag2d"] = outturn.solar.reindex(grid - pd.Timedelta(days=2)).to_numpy()
    local = grid.tz_convert("Europe/London")
    slot = (local.hour * 2 + local.minute // 30).to_numpy()
    X["step"] = ((grid - day) / HALF_HOUR).astype(float)  # how far ahead: 0..47
    X["slot_sin"], X["slot_cos"] = np.sin(2 * np.pi * slot / 48), np.cos(2 * np.pi * slot / 48)
    doy = local.day_of_year.to_numpy()
    X["year_sin"], X["year_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    X["saturday"], X["sunday"] = (local.day_of_week == 5).astype(float), (local.day_of_week == 6).astype(float)
    return X


def build():
    outturn = load_outturns()
    grid = outturn.index[outturn.index >= pd.Timestamp(TRAIN[0], tz="UTC")]
    X = add_inputs(outturn, load_forecasts(grid).join(load_weather(grid)))
    return X.add_prefix("x_").join(outturn[["price", "demand", "wind"]].add_prefix("y_"))


def main():
    df = build()
    df.to_parquet(DATASET)
    miss = df.isna().mean().mul(100).round(2)
    print(f"{len(df)} half-hours, {df.shape[1] - 3} inputs. Columns with gaps (% missing):")
    print(miss[miss > 0].to_string() or "none")


if __name__ == "__main__":
    main()
