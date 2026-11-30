"""Do stocks beat the market more on some quarters' earnings than others?

Each earnings release in the last YEARS years is labeled by the quarter it reports,
from the month the market reacted (day 0, see earnings.py):
  Jan-Mar -> Q4,  Apr-Jun -> Q1,  Jul-Sep -> Q2,  Oct-Dec -> Q3.
Companies with non-calendar fiscal years (e.g. PH, TJX) are labeled by this
calendar reporting season, not their own fiscal quarter.

"Beat" = the stock's day-0 return was above the average stock's return that day.
A chi-square test per stock asks whether its beat rate differs across quarters
more than luck would explain (p < 0.05 = possibly real; with many stocks, expect
about 1 in 20 to pass by chance).

Input : data/clean_daily.parquet, data/earnings_dates.parquet
Output: results/earnings_event_study/quarter_*.csv
Run   : python earnings_quarter_analysis.py [--years 10]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "earnings_event_study"

# stocks that beat the market on 60%+ of earnings days in both 2016-21 and 2021-26,
# plus PH and URI (strong over 10 years, mostly in the later half)
SHORTLIST = ["BRK-B", "KO", "MPWR", "TMUS", "TJX", "LYV", "TMO", "BSX", "RTX", "AEP", "PH", "URI"]
SEASON = {1: "Q4", 2: "Q4", 3: "Q4", 4: "Q1", 5: "Q1", 6: "Q1",
          7: "Q2", 8: "Q2", 9: "Q2", 10: "Q3", 11: "Q3", 12: "Q3"}
QS = ["Q1", "Q2", "Q3", "Q4"]


def chi2_p(g):
    ct = pd.crosstab(g.Q, g.beat)
    return chi2_contingency(ct)[1] if ct.shape == (4, 2) else np.nan


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(DATA / "clean_daily.parquet", columns=["Date", "Ticker", "ret"])
    d["xret"] = d.ret - d.groupby("Date").ret.transform("mean")
    end = d.Date.max()
    start = end - pd.DateOffset(years=args.years)

    e = pd.read_parquet(DATA / "earnings_dates.parquet")
    m = (e[e.known_date > start][["Ticker", "known_date"]]
         .merge(d, left_on=["Ticker", "known_date"], right_on=["Ticker", "Date"]))
    m["Q"] = m.Date.dt.month.map(SEASON)
    m["beat"] = m.xret > 0

    # one row per release
    rel = m[["Ticker", "Date", "Q", "ret", "xret", "beat"]].rename(
        columns={"Date": "day0", "ret": "day0_return", "xret": "day0_excess"})
    rel.to_csv(OUT / "quarter_releases.csv", index=False)

    # per stock x quarter (all stocks)
    long = (m.groupby(["Ticker", "Q"])
              .agg(releases=("beat", "size"), beat_pct=("beat", "mean"),
                   avg_excess_pct=("xret", "mean"), avg_return_pct=("ret", "mean"),
                   avg_abs_move_pct=("ret", lambda r: r.abs().mean()))
              .reset_index())
    for c in ["beat_pct", "avg_excess_pct", "avg_return_pct", "avg_abs_move_pct"]:
        long[c] *= 100
    long["shortlist"] = long.Ticker.isin(SHORTLIST)
    long.round(3).to_csv(OUT / "quarter_by_stock_long.csv", index=False)

    # wide table: beat % and avg excess by quarter, best/worst quarter, p-value
    beat = long.pivot(index="Ticker", columns="Q", values="beat_pct")[QS].add_suffix("_beat_pct")
    xs = long.pivot(index="Ticker", columns="Q", values="avg_excess_pct")[QS].add_suffix("_avg_excess_pct")
    n = long.pivot(index="Ticker", columns="Q", values="releases")[QS].add_suffix("_releases")
    wide = beat.join(xs).join(n)
    bq = beat.copy(); bq.columns = QS
    wide["best_quarter"] = bq.idxmax(axis=1)
    wide["worst_quarter"] = bq.idxmin(axis=1)
    wide["beat_pct_all"] = 100 * m.groupby("Ticker").beat.mean()
    wide["p_value_quarter_effect"] = m.groupby("Ticker").apply(chi2_p)
    wide["shortlist"] = wide.index.isin(SHORTLIST)
    wide.round(3).to_csv(OUT / "quarter_by_stock.csv")
    wide.loc[[t for t in SHORTLIST if t in wide.index]].round(3).to_csv(OUT / "quarter_shortlist.csv")

    # market-wide and shortlist pooled
    def pooled(x, label):
        a = x.groupby("Q").agg(releases=("beat", "size"), beat_pct=("beat", "mean"),
                               avg_excess_pct=("xret", "mean"),
                               avg_abs_move_pct=("ret", lambda r: r.abs().mean()))
        a[["beat_pct", "avg_excess_pct", "avg_abs_move_pct"]] *= 100
        a["group"] = label
        a["p_value_quarter_effect"] = chi2_p(x)
        return a.reset_index()

    pool = pd.concat([pooled(m, f"all {m.Ticker.nunique()} stocks"),
                      pooled(m[m.Ticker.isin(SHORTLIST)], f"shortlist ({len(SHORTLIST)} stocks)")])
    pool.round(3).to_csv(OUT / "quarter_pooled.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"window {start.date()} -> {end.date()}, {len(m):,} releases, {m.Ticker.nunique()} stocks")
    print(wide.loc[[t for t in SHORTLIST if t in wide.index],
                   [f"{q}_beat_pct" for q in QS] + ["best_quarter", "worst_quarter",
                                                    "p_value_quarter_effect"]].round(2).to_string())
    print(pool.round(2).to_string(index=False))
    print(f"\nsaved quarter_releases.csv, quarter_by_stock.csv, quarter_by_stock_long.csv, "
          f"quarter_shortlist.csv, quarter_pooled.csv to {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--years", type=int, default=10)
    main(p.parse_args())
