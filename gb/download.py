"""Download raw data. Each response is saved once in data/raw and never re-fetched."""
import gzip
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from .config import HISTORY_START, PLACES, RAW, TEST, TRAIN

ELEXON = "https://data.elexon.co.uk/bmrs/api/v1"
OPEN_METEO = "https://previous-runs-api.open-meteo.com/v1/forecast"
# "previous_day2" = the value forecast 48 hours before the hour it describes.
WEATHER = [f"{v}_previous_day2" for v in
           ("wind_speed_100m", "temperature_2m", "shortwave_radiation")]


def fetch(name, url, params):
    path = RAW / f"{name}.json.gz"
    if path.exists():
        return
    for attempt in range(6):
        try:
            r = requests.get(url, params=params, timeout=60)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(r.json()).encode()))
            tmp.rename(path)
            return
        if r is not None and r.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{name} failed: {r.status_code if r is not None else 'no response'} "
                       f"{r.text[:200] if r is not None else ''}")


def elexon_jobs():
    end = pd.Timestamp(TEST[1])
    for a in pd.date_range(HISTORY_START, end, freq="7D"):
        b = min(a + pd.Timedelta(days=6), end)
        d0, d1 = f"{a:%Y-%m-%d}", f"{b:%Y-%m-%d}"
        span = {"from": f"{d0}T00:00Z", "to": f"{d1}T23:30Z", "format": "json"}
        days = {"settlementDateFrom": d0, "settlementDateTo": d1, "format": "json"}
        yield f"price/{d0}", f"{ELEXON}/balancing/pricing/market-index", span | {"dataProviders": "APXMIDP"}
        yield f"demand/{d0}", f"{ELEXON}/demand/outturn", days
        yield f"wind/{d0}", f"{ELEXON}/datasets/FUELHH", days | {"fuelType": "WIND"}
        yield f"solar/{d0}", f"{ELEXON}/generation/actual/per-type/wind-and-solar", span
        yield f"dayahead/{d0}", f"{ELEXON}/forecast/generation/wind-and-solar/day-ahead", span | {"processType": "day ahead"}
    # The newest forecasts that had been published by 00:00 UTC on each forecast day.
    for d in pd.date_range(TRAIN[0], TEST[1]):
        q = {"publishTime": f"{d:%Y-%m-%d}T00:00Z", "format": "json"}
        yield f"windfc/{d:%Y-%m-%d}", f"{ELEXON}/forecast/generation/wind/history", q
        yield f"demandfc/{d:%Y-%m-%d}", f"{ELEXON}/forecast/demand/day-ahead/history", q


def weather_available():
    return all((RAW / f"weather/{n}.json.gz").exists() for n, _, _ in PLACES)


def import_weather(file):
    """Use a file downloaded by hand from Open-Meteo (one request covering all PLACES, in order)."""
    places = json.loads(Path(file).read_text())
    assert len(places) == len(PLACES), "expected one block per place"
    for (name, lat, lon), block in zip(PLACES, places):
        assert abs(block["latitude"] - lat) < 0.2 and abs(block["longitude"] - lon) < 0.2, f"wrong place: {name}"
        assert set(WEATHER) <= set(block["hourly"]), f"missing variables: {name}"
        path = RAW / f"weather/{name}.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps(block).encode()))
    print(f"Imported weather for {len(PLACES)} places")


def main():
    jobs = list(elexon_jobs())
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: fetch(*j), jobs))
    print(f"Elexon: {len(jobs)} files cached")
    try:
        for name, lat, lon in PLACES:
            fetch(f"weather/{name}", OPEN_METEO, {
                "latitude": lat, "longitude": lon, "hourly": ",".join(WEATHER),
                "start_date": TRAIN[0], "end_date": TEST[1]})
        print("Open-Meteo: cached")
    except RuntimeError as e:
        print(f"WARNING Open-Meteo unavailable, continuing without weather: {e}")


if __name__ == "__main__":
    # python -m gb.download [--weather file.json]
    import_weather(sys.argv[2]) if sys.argv[1:2] == ["--weather"] else main()
