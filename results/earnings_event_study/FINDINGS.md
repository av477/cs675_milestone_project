# Earnings-day screens: findings

Data: `data/earnings_dates.parquet` (SEC EDGAR 8-K Item 2.02 releases, from `earnings.py`) and `data/clean_daily.parquet` (data ends 2026-08-31).
Day 0 = the first close that knows the release. "Beat" = the stock's day-0 return was above the average stock's return that day. There is no analyst-estimate data, so "beat" means the **stock's reaction**, not an EPS beat.

## 1. Beat the market on 80%+ of earnings days, last 5 years (Aug 2021 – Aug 2026)

File: `beat_rate_last5y.csv` (all stocks)

| Stock | Releases | Beat market | Rose that day | Avg day-0 return | Worst day | Next 20 days vs market |
|---|---|---|---|---|---|---|
| PH | 20 | 80% | 75% | +3.0% | −5.0% | −0.2% |
| BSX | 20 | 80% | 60% | +0.9% | −17.6% | −1.5% |

Chance alone would put about 1.4 of 231 stocks at 80%+ with 20 releases, so finding 2 is about what luck would produce.

## 2. Beat rate ≥ 65%, more up days than down days, bigger up moves than down moves, last 5 years

File: `updown_last5y.csv` (all stocks). 15 stocks pass.
Biggest gains: URI (+3.6% avg excess), MPWR (+3.4%), PH (+2.9%), LRCX, FOXA.
Steadiest (up moves at least twice the down moves): MCD (2.4×), KO (2.4×), CME (2.1×), BAC (1.5×).

## 3. Same screen, last 10 years (Aug 2016 – Aug 2026), beat rate ≥ 60%

File: `updown_last10y.csv` (all stocks, with `beat_2016_21` and `beat_2021_26` for each half). 22 stocks pass.

Consistent in **both** halves (60%+ beat rate in each): BRK-B (81% / 79%), KO (70% / 75%), MPWR (70% / 70%), TMUS (65% / 70%), LYV, TJX, TMO, BSX, RTX, AEP.
Strong mostly in the later half: PH (53% → 80%), URI (55% → 75%).

Caution: across all stocks, the beat rate in 2016–21 barely predicted 2021–26 (correlation 0.05). A random stock has a ~13% chance of reaching 60%+ over 40 releases, so about 30 of 231 would pass by luck.

## 4. Is there a best quarter?

Files: `quarter_shortlist.csv`, `quarter_by_stock.csv` (all stocks, wide), `quarter_by_stock_long.csv`, `quarter_pooled.csv`, `quarter_releases.csv` (one row per release).
Script: `earnings_quarter_analysis.py` (rerun with `--years 5` etc.).
Quarter = calendar reporting season: Jan–Mar → Q4, Apr–Jun → Q1, Jul–Sep → Q2, Oct–Dec → Q3.

| Stock | Q1 | Q2 | Q3 | Q4 | p (quarter effect) |
|---|---|---|---|---|---|
| BRK-B | 78% | 88% | 88% | 70% | 0.75 |
| KO | 70% | 90% | 80% | 50% | 0.22 |
| MPWR | 70% | 80% | 60% | 70% | 0.81 |
| TMUS | 50% | 70% | 80% | 70% | 0.54 |
| TJX | 50% | 80% | 50% | 60% | 0.48 |
| LYV | 90% | 50% | 60% | 60% | 0.27 |
| TMO | 55% | 73% | 70% | 64% | 0.82 |
| BSX | 90% | 80% | 50% | 60% | 0.18 |
| RTX | 60% | 60% | 67% | 80% | 0.75 |
| AEP | 70% | 60% | 40% | 70% | 0.48 |
| PH | 33% | 80% | 90% | 60% | 0.05 |
| URI | 70% | 60% | 60% | 70% | 0.93 |
| **Shortlist pooled** | 65.5% | **72.3%** | 65.8% | 65.1% | 0.60 |
| **All 231 stocks** | 50.4% | 50.8% | 51.8% | 50.7% | 0.80 |

Conclusion: no reliable quarter pattern. Q2 is slightly better for the shortlist and KO/BRK-B are weaker in Q4, but none of it is statistically significant. PH (p = 0.05) is borderline and expected by chance when testing 12 stocks; PH's fiscal year ends in June, so its "Q1" season is its fiscal Q3.

## Other files in this folder

- `summary.csv`, `events.csv`, `car.png`, `reaction.png`: 5-stock event study (AAPL, MSFT, NVDA, JPM, XOM), from `earnings_event_study.py`.
