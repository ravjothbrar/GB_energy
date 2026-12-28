"""Every date and choice that defines the experiment lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DATASET = ROOT / "data" / "halfhourly.parquet"
RESULTS = ROOT / "results"

# Forecast days, UTC, inclusive. A day's forecast is issued at 00:00 UTC that day.
TRAIN = ("2024-10-01", "2025-12-31")
TUNE = ("2026-01-01", "2026-06-30")
TEST = ("2026-07-01", "2026-11-30")
HISTORY_START = "2024-09-20"  # extra days so that lagged inputs exist on day one

TARGETS = ["price", "demand", "wind"]
SPIKE_QUANTILE = 0.95  # taken over TRAIN prices only
N_CONFIGS = 20         # settings tried by every tuned model
SEEDS = [0, 1, 2, 3, 4]
TUNE_SEEDS = [100, 101, 102]  # nets only; kept separate from the seeds that get scored

# Weather points for Open-Meteo (optional source): (name, latitude, longitude)
PLACES = [
    ("hornsea", 53.9, 1.8), ("east_anglia", 52.2, 2.5), ("moray", 58.2, -2.7),
    ("s_scotland", 55.5, -3.5), ("london", 51.5, -0.1), ("manchester", 53.5, -2.2),
]
