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

## 5. Worst 10 stocks on earnings day, by quarter, last 5 years (Sep 2021 – Aug 2026)

Files: `worst10_by_quarter_last5y.csv`, `worst10_by_quarter_last5y.png`. Script: `earnings_worst_by_quarter.py` (`--years`, `--top`).

![Beat rate by quarter for the 10 worst stocks in each quarter](worst10_by_quarter_last5y.png)

The chart shows all 33 stocks that are in any quarter's bottom 10, with their beat rate in every quarter. A box marks the quarters where a stock is in the bottom 10. Most of these stocks lag in one or two quarters and beat the market in others, so a weak quarter rarely means a weak stock overall. EW, EL, NKE, NEM and QCOM are the exception: they beat the market on only 30% of their releases across all quarters.

The table ranks stocks by average day-0 excess return (stock minus the average stock that day). Only stocks with at least 4 releases in that quarter are included (usually 5). Quarters follow the calendar reporting season from section 4.

| Rank | Q1 (Apr–Jun) | Q2 (Jul–Sep) | Q3 (Oct–Dec) | Q4 (Jan–Mar) |
|---|---|---|---|---|
| 1 | NFLX −11.0% | DLTR −11.4% | META −9.2% | INTC −8.7% |
| 2 | EXPE −8.7% | INTC −9.1% | EL −8.1% | EL −6.1% |
| 3 | TGT −7.1% | EW −9.0% | ADSK −7.1% | UNH −6.0% |
| 4 | EL −6.7% | DXCM −8.7% | EW −6.1% | KLAC −5.7% |
| 5 | ANET −6.3% | DG −8.6% | CMG −6.0% | SYF −4.6% |
| 6 | HCA −6.0% | FTNT −7.2% | EBAY −5.9% | PANW −4.5% |
| 7 | PLTR −5.7% | CNC −6.9% | BAX −5.5% | STZ −4.3% |
| 8 | NKE −5.3% | DDOG −6.8% | NEM −5.2% | BKNG −4.3% |
| 9 | AON −4.7% | UPS −6.5% | HCA −4.7% | APD −4.2% |
| 10 | DE −4.6% | QCOM −6.2% | TGT −4.6% | EXPE −4.1% |

Stocks that fell behind the market on every release in that quarter (beat rate 0%): DLTR, UPS and QCOM in Q2, META and EW in Q3, INTC and SYF in Q4.

Stocks in the list for more than one quarter: EL (3 quarters), INTC, EW, TGT, HCA, EXPE (2 each).

Caution: each average comes from about 5 releases, so one crash can put a stock on the list. Examples are NFLX (−35.6% in one Q1 release), DXCM (−41.9%) and CNC (−40.5%). With 231 stocks and so few releases each, the bottom 10 would look this bad by chance too. This is a description of the past, not a forecast.

## 6. Worst 10 stocks on earnings day, by quarter, last 10 years (Sep 2016 – Aug 2026)

Files: `worst10_by_quarter_last10y.csv`, `worst10_by_quarter_last10y.png` (`python earnings_worst_by_quarter.py --years 10`). Same method as section 5. A stock needs at least 8 releases in a quarter to be ranked (usually 10).

| Rank | Q1 (Apr–Jun) | Q2 (Jul–Sep) | Q3 (Oct–Dec) | Q4 (Jan–Mar) |
|---|---|---|---|---|
| 1 | NFLX −6.4% | DLTR −8.9% | EW −6.3% | PANW −5.2% |
| 2 | ANET −5.1% | INTC −7.5% | CMG −6.0% | TTWO −4.6% |
| 3 | EL −4.4% | WBD −5.4% | EBAY −5.5% | QCOM −4.0% |
| 4 | EXPE −3.7% | DG −4.5% | META −5.4% | STZ −3.5% |
| 5 | AZO −3.6% | BAX −4.1% | BAX −4.6% | APD −3.3% |
| 6 | IBM −3.0% | EW −4.0% | AMD −4.3% | INTC −3.2% |
| 7 | NOC −3.0% | CNC −3.9% | NEM −4.2% | KLAC −2.7% |
| 8 | TGT −2.9% | ELV −3.7% | FTNT −3.6% | EXPE −2.7% |
| 9 | ROST −2.8% | RMD −3.7% | EL −3.6% | STE −2.5% |
| 10 | HCA −2.7% | DOW −3.1% | ADSK −3.2% | UNH −2.3% |

![Beat rate by quarter for the 10 worst stocks in each quarter, last 10 years](worst10_by_quarter_last10y.png)

Compared with 5 years:

- The averages are about half as large (the worst is −8.9% instead of −11.4%), because 10 releases dilute a single crash.
- 26 of the 40 places are taken by the same stocks as in the 5-year list. This overlap is expected: the last 5 years make up half of the 10-year window.
- **Weak in both halves** (2016–21 and 2021–26, average day-0 excess return in that quarter): DLTR Q2 (−6.3% / −11.4%), INTC Q2 (−6.0% / −9.1%), WBD Q2 (−4.7% / −6.1%), EW Q3 (−6.6% / −6.1%), CMG Q3 (−5.9% / −6.0%), EBAY Q3 (−5.1% / −5.9%), PANW Q4 (−5.9% / −4.5%), QCOM Q4 (−3.9% / −4.1%) and AZO Q1 (−4.0% / −3.2%). These are the most consistent patterns.
- **Weak only in the recent half:** TGT Q1, EXPE Q1, EW Q2, EL Q3, INTC Q4 and UNH Q4 were near or above the market in 2016–21. Their place on the list comes from 2021–26.
- **Lowest overall beat rate** across all quarters: NEM (32%), then AZO, EW and INTC (35% each).

Caution: across all 917 stock-quarters, a stock's average in 2016–21 barely predicts its average in 2021–26 (correlation 0.05). Even the patterns that held in both halves could be chance, given how many stocks were searched.

## 7. How likely are the worst stocks to lag again?

Files: `worst_probability.csv`, `worst_probability.png`. Script: `earnings_worst_probability.py`.

This section rates all 54 stock-quarters from the 5- and 10-year bottom-10 lists using 10 years of releases.

Ratings:

- **Stronger:** lagged on average in both 2016–21 and 2021–26, and a lag rate this high would happen less than 5% of the time if the stock were a coin flip.
- **Moderate:** one of the two.
- **Weak:** neither.

| Rating | Stock-quarters (past lag rate, 10 years) |
|---|---|
| Stronger (11) | EW Q3 (90%), DLTR Q2 (90%), QCOM Q4 (90%), TTWO Q4 (89%), CMG Q3, EBAY Q3, META Q3, NEM Q3, INTC Q2, WBD Q2, ELV Q2 (80% each) |
| Moderate (21) | NFLX Q1, AZO Q1 (80%), DOW Q2 (75%), FTNT Q3, APD Q4 (73%), BAX Q3, DG Q2, BAX Q2, STE Q4, ANET Q1, NOC Q1, DDOG Q2 (70–71%), and 9 more at 55–67% |
| Weak (22) | Mostly stocks that were weak only in 2021–26, such as TGT Q1, EXPE Q1, INTC Q4, UNH Q4 and EL Q3 |

![Past lag rate vs estimated chance of lagging again](worst_probability.png)

**Estimated chance of lagging again:** about 50–57%. A stock's past lag rate (70–90%) is not a good estimate of its chance of lagging again. The empirical-Bayes estimate pulls each stock toward the market average by how much stock-quarters really differ from each other. Across all 924 stock-quarters, the true spread of average day-0 excess return is only 0.46%, against about 7% of noise per release. So every estimate lands near 50%, and the highest is QCOM Q4 at 57%.

Two checks agree:

- **Multiple testing:** after adjusting for testing 924 stock-quarters (Benjamini-Hochberg), no stock-quarter's lag rate is significant. The smallest q-value is 1.0.
- **Out of sample:** the 40 worst stock-quarters of 2016–21 lagged on 52.5% of their 217 releases in 2021–26, against 48.9% for all stock-quarters. That gap is about 1 standard error (3.4%). Their average day-0 excess return was −0.8%.

Conclusion: the "stronger" group is where any real pattern most likely sits, but even there the chance of lagging on the next release is only slightly better than a coin flip. Use these as a watchlist, not as a trading signal.

## 8. Worst 10 stocks on earnings day across all quarters, last 10 years (Sep 2016 – Aug 2026)

File: `worst10_overall_last10y.csv` (`python earnings_worst_by_quarter.py --years 10`; the 5-year version is `worst10_overall_last5y.csv`). The 10 stocks with the lowest average day-0 excess return over all their releases (about 40 each), whatever the quarter. 224 stocks have the 32+ releases needed to be ranked.

| Rank | Stock | Releases | Avg excess | Beat market | Quarters lagging (of 4) | 2016–21 | 2021–26 | Worst day |
|---|---|---|---|---|---|---|---|---|
| 1 | INTC | 40 | −2.7% | 35% | 3 | −1.9% | −3.4% | −24.1% |
| 2 | EW | 40 | −2.5% | 35% | 3 | −1.5% | −3.4% | −31.4% |
| 3 | BAX | 44 | −2.3% | 43% | 4 | −0.8% | −3.9% | −21.3% |
| 4 | DLTR | 40 | −2.0% | 48% | 2 | −1.9% | −2.2% | −21.9% |
| 5 | WBD | 41 | −1.9% | 37% | 4 | −1.2% | −2.5% | −18.8% |
| 6 | EBAY | 41 | −1.7% | 39% | 3 | −1.7% | −1.7% | −15.4% |
| 7 | DG | 41 | −1.6% | 41% | 4 | −0.4% | −2.7% | −32.5% |
| 8 | NEM | 40 | −1.5% | 33% | 3 | −0.9% | −2.0% | −14.7% |
| 9 | EL | 40 | −1.4% | 50% | 3 | +2.0% | −4.9% | −19.8% |
| 10 | MGM | 44 | −1.4% | 36% | 4 | −1.5% | −1.3% | −11.9% |

- **Most consistent:** INTC, EW, WBD, NEM and MGM. Each beat the market on only 33–37% of releases, lagged in at least 3 of the 4 quarters, and lagged in both halves of the decade.
- **DLTR:** its average is pulled down mostly by Q2 (−8.9%). It beat the market on 48% of releases, almost a coin flip.
- **EL:** beat the market in 2016–21 (+2.0%). All of its weakness is recent.

The same 10 stocks by quarter (average day-0 excess return, beat rate in brackets; file `worst10_overall_last10y_by_quarter.csv`):

| Stock | Q1 (Apr–Jun) | Q2 (Jul–Sep) | Q3 (Oct–Dec) | Q4 (Jan–Mar) | Worst quarter |
|---|---|---|---|---|---|
| INTC | −1.4% (20%) | **−7.5% (20%)** | +1.6% (70%) | −3.2% (30%) | Q2 |
| EW | +0.9% (40%) | −4.0% (50%) | **−6.3% (10%)** | −0.4% (40%) | Q3 |
| BAX | −0.5% (50%) | −4.1% (30%) | **−4.6% (30%)** | −0.7% (57%) | Q3 |
| DLTR | +0.5% (50%) | **−8.9% (10%)** | +2.1% (80%) | −1.9% (50%) | Q2 |
| WBD | −0.9% (40%) | **−5.4% (20%)** | −1.0% (55%) | −0.2% (30%) | Q2 |
| EBAY | −2.4% (30%) | −0.7% (40%) | **−5.5% (20%)** | +1.6% (64%) | Q3 |
| DG | −0.1% (50%) | **−4.5% (30%)** | −0.6% (40%) | −1.1% (45%) | Q2 |
| NEM | +1.9% (50%) | −1.8% (30%) | **−4.2% (20%)** | −1.8% (30%) | Q3 |
| EL | **−4.4% (40%)** | +2.5% (60%) | −3.6% (40%) | −0.3% (60%) | Q1 |
| MGM | **−2.2% (33%)** | −1.3% (40%) | −1.2% (45%) | −0.8% (27%) | Q1 |

Q2 and Q3 hold most of the damage: 4 of the 10 are worst in Q2, 4 in Q3 and 2 in Q1. Q4 is the mildest quarter for this group; no stock averages worse than −3.2% there.

Caution: with about 40 releases each, these averages are steadier than the per-quarter ones, but this is still the bottom 10 of 224 stocks. After adjusting for testing that many stocks, none of their beat rates is statistically significant. The lowest chance value is NEM's 0.01, against about 0.0002 needed.

## Other files in this folder

- `summary.csv`, `events.csv`, `car.png`, `reaction.png`: 5-stock event study (AAPL, MSFT, NVDA, JPM, XOM), from `earnings_event_study.py`.
