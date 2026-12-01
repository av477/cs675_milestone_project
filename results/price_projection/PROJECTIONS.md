# Projected share prices: 1, 5 and 10 years

Script: [`price_projection.py`](../../price_projection.py). Data ends 2026-08-31, so the targets
are 2027-08-31, 2031-08-31 and 2036-08-31. Prices are share prices (split-adjusted Close)
**without dividends**.

> This is a statistical exercise for the course project, not investment advice. The ranges
> are wide because long-term stock prices are genuinely uncertain.

## Method

Daily backtest models can't do this: they rank stocks for the next day, and their
out-of-sample R² is about 0. Long-horizon projections use the standard model of stock
prices, a random walk with drift (log-normal prices):

- **Growth rate**, two ways:
  1. **Own past performance:** each stock's own average yearly growth since 2000.
  2. **Shrunk toward the average stock** (empirical Bayes): the stock's own history is
     weighted by how much growth truly differs between stocks compared with how noisy each
     stock's estimate is.
- **Volatility:** half full-history, half the last 3 years. It sets how wide each stock's
  range is.
- **Ranges:** the 80% range runs from the 10th to the 90th percentile, and the 50% range
  from the 25th to the 75th. They widen with the square root of time.

**Result of the shrinkage (method 2):** the data puts almost **no weight on a stock's own past growth**,
so every stock's median grows at the all-stock average of **9.2% a year**. That's not a
flaw in the code. Across the 231 stocks, past growth barely predicted future growth:

| Past period → next period | Correlation | Slope |
|---|---|---|
| 1999–2008 → 2008–2017 | −0.01 | −0.01 |
| 2006–2016 → 2016–2026 | +0.09 | +0.08 |
| 2011–2016 → 2016–2021 | +0.38 | +0.51 |
| 2016–2021 → 2021–2026 | −0.03 | −0.03 |

So in method 2, NVDA's 34% a year and AAPL's 24% a year since 2000 are *not* used as forecasts. What
differs between stocks is the **width of the range**: volatile stocks (NVDA, AMZN) have
much wider ranges than steady ones (KO, JNJ, BRK-B).

## Projections based on each stock's own past performance

Each stock grows at **its own average yearly price growth since 2000** (since 2004 for
GOOGL), with its own volatility. The range also includes the uncertainty in that growth
rate, which is why the 10-year ranges get very wide for fast growers.

| Stock | Price now | Past growth per year (history) | 1 year: median (change)<br>80% range | 5 years: median (change)<br>80% range | 10 years: median (change)<br>80% range |
|---|---|---|---|---|---|
| AAPL | $317 | +24.2% (27 yrs) | $393 (+24%)<br>$254–$608 | $935 (+195%)<br>$321–$2,725 | $2,761 (+772%)<br>$523–$14,585 |
| MSFT | $507 | +8.5% (27 yrs) | $550 (+8%)<br>$381–$795 | $762 (+50%)<br>$313–$1,854 | $1,144 (+126%)<br>$292–$4,482 |
| NVDA | $221 | +33.7% (27 yrs) | $295 (+34%)<br>$148–$588 | $943 (+327%)<br>$177–$5,029 | $4,029 (+1,725%)<br>$305–$53,179 |
| AMZN | $260 | +16.5% (27 yrs) | $303 (+17%)<br>$179–$513 | $558 (+115%)<br>$153–$2,033 | $1,197 (+361%)<br>$159–$8,977 |
| GOOGL | $339 | +25.0% (22 yrs) | $424 (+25%)<br>$284–$633 | $1,036 (+205%)<br>$393–$2,732 | $3,160 (+831%)<br>$710–$14,073 |
| JPM | $356 | +7.8% (27 yrs) | $384 (+8%)<br>$259–$568 | $518 (+45%)<br>$197–$1,361 | $753 (+111%)<br>$166–$3,409 |
| XOM | $161 | +5.5% (27 yrs) | $170 (+5%)<br>$122–$235 | $210 (+30%)<br>$96–$461 | $274 (+70%)<br>$82–$913 |
| JNJ | $266 | +6.8% (27 yrs) | $284 (+7%)<br>$223–$362 | $370 (+39%)<br>$206–$663 | $514 (+93%)<br>$210–$1,254 |
| KO | $89 | +4.4% (27 yrs) | $93 (+4%)<br>$73–$118 | $110 (+24%)<br>$61–$198 | $136 (+54%)<br>$55–$338 |
| BRK-B | $504 | +10.5% (27 yrs) | $557 (+11%)<br>$435–$713 | $831 (+65%)<br>$455–$1,517 | $1,369 (+172%)<br>$539–$3,480 |

### Percentage change from today's price (own past performance)

Median change in **bold**, with the 80% range of changes in brackets.

| Stock | 1 year | 5 years | 10 years |
|---|---|---|---|
| AAPL | **+24%** (−20% to +92%) | **+195%** (+1% to +760%) | **+772%** (+65% to +4,503%) |
| MSFT | **+8%** (−25% to +57%) | **+50%** (−38% to +265%) | **+126%** (−42% to +784%) |
| NVDA | **+34%** (−33% to +167%) | **+327%** (−20% to +2,178%) | **+1,725%** (+38% to +23,987%) |
| AMZN | **+17%** (−31% to +97%) | **+115%** (−41% to +683%) | **+361%** (−39% to +3,356%) |
| GOOGL | **+25%** (−16% to +87%) | **+205%** (+16% to +705%) | **+831%** (+109% to +4,047%) |
| JPM | **+8%** (−27% to +60%) | **+45%** (−45% to +282%) | **+111%** (−53% to +857%) |
| XOM | **+5%** (−24% to +46%) | **+30%** (−41% to +186%) | **+70%** (−49% to +467%) |
| JNJ | **+7%** (−16% to +36%) | **+39%** (−22% to +149%) | **+93%** (−21% to +372%) |
| KO | **+4%** (−18% to +33%) | **+24%** (−31% to +123%) | **+54%** (−38% to +281%) |
| BRK-B | **+11%** (−14% to +41%) | **+65%** (−10% to +201%) | **+172%** (+7% to +590%) |

If the next 10 years repeat each stock's past, NVDA (+33.7% a year) and GOOGL (+25.0%) would
grow about 18× and 9×, while KO (+4.4%) and XOM (+5.5%) would grow far less than the
average stock. The section on past forecasts below shows how risky that assumption is.

Files: `projections_own_history.csv` and `projection_fan_own_history.png`.

## Projections with growth shrunk toward the average stock

| Stock | Price now | 1 year: median (change)<br>80% range | 5 years: median (change)<br>80% range | 10 years: median (change)<br>80% range | Volatility |
|---|---|---|---|---|---|
| AAPL | $317 | $346 (+9%)<br>$226–$529 | $493 (+56%)<br>$191–$1,274 | $767 (+142%)<br>$200–$2,937 | 33% a year |
| MSFT | $507 | $554 (+9%)<br>$386–$795 | $789 (+56%)<br>$352–$1,766 | $1,227 (+142%)<br>$393–$3,837 | 28% a year |
| NVDA | $221 | $241 (+9%)<br>$123–$473 | $343 (+56%)<br>$76–$1,551 | $534 (+142%)<br>$63–$4,507 | 53% a year |
| AMZN | $260 | $284 (+9%)<br>$170–$474 | $404 (+56%)<br>$128–$1,274 | $629 (+142%)<br>$124–$3,188 | 40% a year |
| GOOGL | $339 | $371 (+9%)<br>$251–$548 | $528 (+56%)<br>$220–$1,267 | $821 (+142%)<br>$238–$2,832 | 31% a year |
| JPM | $356 | $389 (+9%)<br>$265–$570 | $554 (+56%)<br>$236–$1,301 | $861 (+142%)<br>$257–$2,881 | 30% a year |
| XOM | $161 | $176 (+9%)<br>$128–$242 | $250 (+56%)<br>$122–$512 | $389 (+142%)<br>$142–$1,070 | 25% a year |
| JNJ | $266 | $290 (+9%)<br>$229–$369 | $413 (+56%)<br>$243–$705 | $643 (+142%)<br>$303–$1,367 | 19% a year |
| KO | $89 | $97 (+9%)<br>$76–$123 | $138 (+56%)<br>$81–$234 | $214 (+142%)<br>$101–$454 | 19% a year |
| BRK-B | $504 | $551 (+9%)<br>$433–$701 | $784 (+56%)<br>$457–$1,344 | $1,219 (+142%)<br>$569–$2,613 | 19% a year |

### Percentage change from today's price

Median change in **bold**, with the 80% range of changes in brackets.

| Stock | 1 year | 5 years | 10 years |
|---|---|---|---|
| AAPL | **+9%** (−29% to +67%) | **+56%** (−40% to +302%) | **+142%** (−37% to +827%) |
| MSFT | **+9%** (−24% to +57%) | **+56%** (−31% to +248%) | **+142%** (−23% to +656%) |
| NVDA | **+9%** (−44% to +114%) | **+56%** (−66% to +603%) | **+142%** (−71% to +1941%) |
| AMZN | **+9%** (−35% to +83%) | **+56%** (−51% to +390%) | **+142%** (−52% to +1127%) |
| GOOGL | **+9%** (−26% to +62%) | **+56%** (−35% to +273%) | **+142%** (−30% to +734%) |
| JPM | **+9%** (−25% to +60%) | **+56%** (−34% to +265%) | **+142%** (−28% to +709%) |
| XOM | **+9%** (−21% to +50%) | **+56%** (−24% to +218%) | **+142%** (−12% to +565%) |
| JNJ | **+9%** (−14% to +39%) | **+56%** (−9% to +165%) | **+142%** (+14% to +414%) |
| KO | **+9%** (−14% to +38%) | **+56%** (−9% to +164%) | **+142%** (+14% to +412%) |
| BRK-B | **+9%** (−14% to +39%) | **+56%** (−9% to +167%) | **+142%** (+13% to +418%) |

Every median rises by the same amount (+9%, +56%, +142%) because every stock gets the same 9.2% a year growth rate (see Method). The ranges differ: a volatile stock like NVDA could plausibly lose 71% or gain over 1,900% in 10 years, while the 10-year 80% range for steady stocks like KO, JNJ and BRK-B stays above today's price.

Full numbers, including the 50% ranges, the % change for every level (`*_change_pct` columns), volatility and each stock's own-history growth,
are in `projections.csv`. The chart `projection_fan.png` shows 10 years of history and the
projected median and ranges for each stock.

## Does it work? Checking past forecasts

Both methods were fitted using only data up to 1, 5 and 10 years before 2026-08-31, and
their forecasts were compared with the actual 2026-08-31 price.

### All stocks (218–231)

| Horizon | Method | Actual inside the 80% range | Actual inside the 50% range | Actual ÷ predicted median | Typical miss of the median |
|---|---|---|---|---|---|
| 1 year | Own past performance | 87% | 60% | 1.03 | ×1.19 |
| 1 year | Shrunk toward average | 86% | 63% | 1.02 | ×1.17 |
| 5 years | Own past performance | 90% | 64% | 0.87 | ×1.56 |
| 5 years | Shrunk toward average | 88% | 71% | 0.90 | ×1.40 |
| 10 years | Own past performance | 91% | 67% | 1.09 | ×1.83 |
| 10 years | Shrunk toward average | 85% | 62% | 1.26 | ×1.57 |

"Typical miss" is the median factor between the forecast and the actual price (×1.5 means
the forecast was 1.5 times too high or too low).

- **Both methods' ranges are honest:** the actual price fell inside the 80% range 85–91% of
  the time.
- **The shrunk median is more accurate over 5 and 10 years** (typical miss ×1.40 and ×1.57,
  against ×1.56 and ×1.83 when each stock's own past is used). Over 1 year the two are
  almost the same.

### These 10 stocks

| Horizon | Own past: inside 80% range | Shrunk: inside 80% range | Own past: typical miss | Shrunk: typical miss | Own past closer |
|---|---|---|---|---|---|
| 10 years | 8/10 | 6/10 | ×1.62 | ×2.60 | 6/10 |
| 5 years | 9/10 | 9/10 | ×1.47 | ×1.20 | 3/10 |
| 1 year | 9/10 | 9/10 | ×1.10 | ×1.17 | 5/10 |

Forecasts made on 2016-08-31 for 2026-08-31:

| Stock | Price in 2016 | Own-past forecast | Shrunk forecast | Actual 2026 |
|---|---|---|---|---|
| AAPL | $27 | $190 | $61 | **$317** |
| MSFT | $57 | $57 | $132 | **$507** |
| NVDA | $1.52 | $8 | $3.5 | **$221** |
| AMZN | $38 | $140 | $88 | **$260** |
| GOOGL | $39 | $391 | $91 | **$339** |
| JPM | $68 | $82 | $155 | **$356** |
| XOM | $87 | $141 | $200 | **$161** |
| JNJ | $119 | $211 | $274 | **$266** |
| KO | $43 | $56 | $100 | **$89** |
| BRK-B | $150 | $360 | $345 | **$504** |

For these 10 stocks, own past performance did better over 10 years but worse over 5 years.
That's expected: these 10 were chosen **today** as large, successful companies, so they're
the stocks whose past growth happened to continue (survivorship bias). Across all stocks,
which is the fair test, leaning on each stock's own past made the forecasts less accurate.

**Which to use?** The own-past projection answers "what if each stock keeps doing what it
did before?". The shrunk projection is the better forecast on average. Reporting both
shows the range of reasonable assumptions.

## Limitations

- **Fat tails:** real returns have more extreme moves (crashes, booms) than a normal
  distribution allows.
- **No company information:** earnings, valuation, interest rates and the economy aren't
  used, only price history.
- **Survivorship bias:** the 232 stocks are today's S&P 500 members, so companies that
  failed or were dropped are missing, which makes the average growth rate look higher.
- **Dividends** aren't included. Total return for payers like KO, XOM and JNJ would be
  about 2–3% a year higher than the share-price growth shown.
