# Does learning together beat learning apart? A GB power experiment

**Question.** For Great Britain's power market, does one small neural net that learns price, demand and wind together forecast better than separate nets, especially in price spikes?

**Answer.** On price, yes in this test, but all the trained models did badly. On demand and wind, no clear gain.

**Method**
- **Data:** half-hourly Elexon data, October 2024 to November 2026, plus Open-Meteo weather as forecast 48 hours ahead. Price is the APX market index: short-term trades, less dominated by last-minute imbalance than system price.
- **Task:** at 00:00 UTC each day, forecast the next 48 half-hours using only past values and forecasts already made.
- **Models:** yesterday and last week (naive), separate and joint neural nets, separate and joint XGBoost.
- **Fairness:** same inputs, 20 settings tried and 5 scoring seeds for every trained model.
- **Split:** train to December 2025, tune January to June 2026, then test once on July to November 2026. The code was committed before the test ran (`44f79a6`).
- **Spikes:** prices above the training period's 95th percentile (£125.08/MWh).

**Final test result**

| Average error (MAE) | Price, £/MWh | Price in spikes | Demand, MW | Wind, MW |
|---|---|---|---|---|
| Joint net | **29.82** | 33.66 | 873 | 900 |
| Separate nets | 35.53 | 41.72 | 828 | 903 |
| Joint XGBoost | 42.01 | 52.58 | 853 | 895 |
| Separate XGBoost | 43.05 | 53.80 | **648** | **872** |
| Same time yesterday | 32.43 | **28.10** | 1,839 | 3,622 |

- **Joint minus separate nets, price:** −5.70 (95% range −8.60 to −2.80), and −8.06 in spikes (−12.16 to −3.85). Demand and wind ranges include zero.
- **Why price errors were so large:** average price rose from £96 in June to £200 in November, well above any month in training. The joint net was £21 too low on average, the separate nets £27.
- **The joint net is not clearly better than copying yesterday's price:** −2.60 (−6.09 to +0.77). In spikes, yesterday wins.
- **True extremes** (top 5% of test prices, checked afterwards): no clear difference between joint and separate nets.

![Model comparison](results/comparison.png)

**Limitations**
- 68% of test half-hours counted as "spikes", so that column mostly measures high prices.
- One test period, with one unusual price rise and no December to February data.
- Joint and separate nets ended up with different settings, so this does not prove that shared learning caused the gain.
- The price feed has no publish time. I assume prices are known shortly after midnight.
- This is one small net design, not a foundation model or a trading result.

**Run it** (Python 3.13): `pip install -r requirements.txt && python run.py`, then open `dashboard/index.html`.

Data: contains BMRS data © Elexon Limited; weather by Open-Meteo.com (CC BY 4.0). Independent student project, not affiliated with any energy company.
