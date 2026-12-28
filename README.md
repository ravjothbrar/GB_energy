# Does learning together beat learning apart? A GB power experiment

**Status: rehearsal. The final test has not been run, and weather data is not in yet.**

**Question.** For Great Britain's power market, does one small neural net that learns price, demand and wind together forecast better than separate nets, especially in price spikes?

**Method**
- **Data:** half-hourly Elexon data, October 2024 to November 2026. Price is the APX market index: short-term trades, less dominated by last-minute imbalance than system price.
- **Task:** at 00:00 UTC each day, forecast the next 48 half-hours, using only past values and official wind, solar and demand forecasts already published.
- **Models:** yesterday and last week (naive), LightGBM per target, a neural net per target, and the same net trained jointly.
- **Fairness:** both kinds of net get the same inputs, the same 20 settings, 3 tuning seeds and 5 scoring seeds.
- **Split:** train to December 2025, tune January to June 2026, final test July to November 2026 (locked).
- **Spikes:** prices above the training period's 95th percentile (£125.08/MWh).

**Rehearsal result** (tuning period, so optimistic). No clear difference between joint and separate nets.

| Price MAE, £/MWh | All | Spikes |
|---|---|---|
| Joint net | 14.70 | 29.24 |
| Separate nets | 14.38 | 29.34 |
| LightGBM | 16.29 | 32.85 |
| Yesterday / last week | 24.56 / 28.04 | 34.39 / 46.34 |

Joint minus separate: +0.33 overall (95% range −0.16 to +0.83) and −0.10 in spikes (−2.35 to +2.30). Both include zero. LightGBM beat both nets on demand and wind overall.

![Model comparison](results/comparison.png)

**Limitations**
- Spikes cluster on certain days, and prices have risen, so many "spikes" are just high prices. The most extreme ones were missed.
- The final test has no December to February data.
- The official forecasts do much of the work, leaving less for a joint model to find.
- Open-Meteo weather is missing so far because of its daily request limit.
- The price feed has no publish time. I assume prices are known shortly after midnight.
- This is one small net design, not a foundation model, and not a trading result.

**Run it** (Python 3.13)
```bash
pip install -r requirements.txt && python run.py
```
Open `dashboard/index.html` for the interactive version. `python run.py --final` scores the test period once.

Data: contains BMRS data © Elexon Limited. Independent student project, not affiliated with any energy company.
