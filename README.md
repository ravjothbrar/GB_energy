# Does learning together beat learning apart? A GB power experiment

**Status: rehearsal. The final test has not been run yet.**

**Question.** For Great Britain's power market, does one small neural net that learns price, demand and wind together forecast better than separate nets, especially in price spikes?

**Method**
- **Data:** half-hourly Elexon data, October 2024 to November 2026, plus Open-Meteo weather for six places, as forecast 48 hours ahead. Price is the APX market index: short-term trades, less dominated by last-minute imbalance than system price.
- **Task:** at 00:00 UTC each day, forecast the next 48 half-hours, using only past values, those weather forecasts, and official wind, solar and demand forecasts already published.
- **Models:** yesterday and last week (naive), LightGBM per target, a neural net per target, and the same net trained jointly.
- **Fairness:** both kinds of net get the same inputs, the same 20 settings, 3 tuning seeds and 5 scoring seeds.
- **Split:** train to December 2025, tune January to June 2026, final test July to November 2026 (locked).
- **Spikes:** prices above the training period's 95th percentile (£125.08/MWh).

**Rehearsal result** (tuning period, so optimistic). The joint net leads on price, but not clearly. It is clearly worse on demand overall. Wind shows no clear difference.

| Price MAE, £/MWh | All | Spikes |
|---|---|---|
| Joint net | 15.31 | 29.70 |
| Separate nets | 15.89 | 31.69 |
| LightGBM | 16.55 | 33.59 |
| Yesterday / last week | 24.56 / 28.04 | 34.39 / 46.34 |

Joint minus separate: −0.58 overall (95% range −1.23 to +0.01) and −1.99 in spikes (−4.25 to +0.09). Both just include zero. LightGBM beat both nets on demand and wind. Adding weather helped every model on demand and wind overall, but made every model's price error worse. I kept it because it was in the plan.

![Model comparison](results/comparison.png)

**Limitations**
- Spikes cluster on certain days, and prices have risen, so many "spikes" are just high prices. The most extreme ones were missed.
- The final test has no December to February data.
- The official forecasts do much of the work, leaving less for a joint model to find.
- The price feed has no publish time. I assume prices are known shortly after midnight.
- This is one small net design, not a foundation model, and not a trading result.

**Run it** (Python 3.13)
```bash
pip install -r requirements.txt && python run.py
```
Open `dashboard/index.html` for the interactive version. `python run.py --final` scores the test period once.

Data: contains BMRS data © Elexon Limited; weather by Open-Meteo.com (CC BY 4.0). Independent student project, not affiliated with any energy company.
