"""Worst stocks on earnings day, by quarter, over the last YEARS years, plus a chart.

For each calendar reporting season (Q1 = Apr-Jun releases, ... Q4 = Jan-Mar, see
earnings_quarter_analysis.py) the stocks are ranked by their average day-0 excess
return (stock minus the average stock that day). Stocks need at least 80% of the
releases a full window would have in that quarter (4 of 5 years, 8 of 10) to be ranked.

The chart shows every stock that is in any quarter's bottom TOP, with its beat rate
(share of releases where it beat the market on day 0) in each quarter. Cells are
red below 50% and blue above; a dark border marks the quarters where the stock is in
the bottom TOP.

It also ranks the worst stocks across all quarters together (every release in the
window, whatever the quarter).

Input : results/earnings_event_study/quarter_releases.csv (from earnings_quarter_analysis.py)
Output: results/earnings_event_study/worst{TOP}_by_quarter_last{YEARS}y.csv
        results/earnings_event_study/worst{TOP}_by_quarter_last{YEARS}y.png
        results/earnings_event_study/worst{TOP}_overall_last{YEARS}y.csv
Run   : python earnings_worst_by_quarter.py [--years 5] [--top 10]
        (quarter_releases.csv covers 10 years; for more, rerun
         earnings_quarter_analysis.py --years N first)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "earnings_event_study"
DATA_END = pd.Timestamp("2026-08-31")   # last day in data/clean_daily.parquet
MIN_SHARE = 0.8             # share of a full window's releases a stock needs
QS = ["Q1", "Q2", "Q3", "Q4"]
Q_LABEL = {"Q1": "Q1\nApr–Jun", "Q2": "Q2\nJul–Sep", "Q3": "Q3\nOct–Dec", "Q4": "Q4\nJan–Mar"}

# diverging: red (lags the market) <- gray (50%) -> blue (beats the market)
CMAP = LinearSegmentedColormap.from_list(
    "beat", ["#b8282a", "#ec4647", "#f5a3a3", "#efefef", "#9dc8f7", "#338ced", "#1757ac"])
TEXT, TEXT_2, GRID = "#191919", "#666666", "#d9d9d9"


def stats(releases, years):
    start = DATA_END - pd.DateOffset(years=years)
    if releases.day0.min() > start + pd.Timedelta(days=31):
        raise SystemExit(f"quarter_releases.csv starts {releases.day0.min().date()}: rerun "
                         f"earnings_quarter_analysis.py --years {years}")
    r = releases[releases.day0 > start]
    g = (r.groupby(["Q", "Ticker"])
          .agg(releases=("beat", "size"), avg_excess_pct=("day0_excess", "mean"),
               avg_return_pct=("day0_return", "mean"), beat_pct=("beat", "mean"),
               worst_day_pct=("day0_excess", "min"),
               down_days=("day0_return", lambda x: int((x < 0).sum())))
          .reset_index())
    for c in ["avg_excess_pct", "avg_return_pct", "beat_pct", "worst_day_pct"]:
        g[c] *= 100
    pooled = r.groupby("Q").agg(beat_pct=("beat", "mean"), avg_excess_pct=("day0_excess", "mean"),
                                releases=("beat", "size")) * [100, 100, 1]
    return r, g, pooled


def worst_overall(r, top, years):
    """Worst stocks over all releases in the window, whatever the quarter."""
    mid = DATA_END - pd.DateOffset(months=6 * years)   # splits the window into two halves
    g = (r.groupby("Ticker")
          .agg(releases=("beat", "size"), beats=("beat", "sum"),
               avg_excess_pct=("day0_excess", "mean"), median_excess_pct=("day0_excess", "median"),
               worst_day_pct=("day0_excess", "min")))
    g = g[g.releases >= round(MIN_SHARE * 4 * years)]
    g["beat_pct"] = 100 * g.beats / g.releases
    by_q = r.groupby(["Ticker", "Q"]).day0_excess.mean().unstack()
    g["quarters_lagging"] = (by_q < 0).sum(axis=1)
    half = (r.assign(h=np.where(r.day0 <= mid, "first", "second"))
             .groupby(["Ticker", "h"]).day0_excess.mean().unstack())
    g["avg_excess_first_half_pct"] = half["first"]
    g["avg_excess_second_half_pct"] = half["second"]
    g["lagged_both_halves"] = (half["first"] < 0) & (half["second"] < 0)
    # chance of beating the market this rarely if the stock were a coin flip
    g["p_chance"] = binom.cdf(g.beats, g.releases, r.beat.mean())
    for c in ["avg_excess_pct", "median_excess_pct", "worst_day_pct",
              "avg_excess_first_half_pct", "avg_excess_second_half_pct"]:
        g[c] *= 100
    t = g.nsmallest(top, "avg_excess_pct").reset_index()
    t.insert(0, "rank", range(1, len(t) + 1))
    return t.drop(columns="beats")


def worst(g, top, years):
    g = g[g.releases >= max(3, round(MIN_SHARE * years))]
    out = []
    for q in QS:
        t = g[g.Q == q].nsmallest(top, "avg_excess_pct").copy()
        t.insert(1, "rank", range(1, len(t) + 1))
        out.append(t)
    return pd.concat(out)


def chart(g, w, pooled, r, top, years, path):
    tickers = w.Ticker.unique()
    beat = g.pivot(index="Ticker", columns="Q", values="beat_pct").reindex(index=tickers, columns=QS)
    xs = g.pivot(index="Ticker", columns="Q", values="avg_excess_pct").reindex(index=tickers, columns=QS)
    overall = r[r.Ticker.isin(tickers)].groupby("Ticker").beat.mean() * 100
    order = overall.sort_values().index           # worst overall beat rate at the top
    beat, xs = beat.loc[order], xs.loc[order]
    flagged = set(zip(w.Ticker, w.Q))

    n = len(order)
    fig, ax = plt.subplots(figsize=(8.2, 0.36 * (n + 2) + 1.6))
    norm = TwoSlopeNorm(vmin=0, vcenter=50, vmax=100)

    def cell(y, j, b, x, bold=False):
        ax.add_patch(Rectangle((j + 0.03, y + 0.05), 0.94, 0.9, color=CMAP(norm(b)), lw=0))
        dark = b <= 25 or b >= 75
        col = "white" if dark else TEXT
        ax.text(j + 0.44, y + 0.5, f"{b:.0f}%", ha="right", va="center", fontsize=9,
                color=col, fontweight="bold" if bold else "normal")
        ax.text(j + 0.52, y + 0.5, f"{x:+.1f}%", ha="left", va="center", fontsize=7.5,
                color=col if dark else TEXT_2)
        if bold:
            ax.add_patch(Rectangle((j + 0.03, y + 0.05), 0.94, 0.9, fill=False,
                                   ec=TEXT, lw=1.6))

    for i, tk in enumerate(order):
        for j, q in enumerate(QS):
            b, x = beat.loc[tk, q], xs.loc[tk, q]
            if np.isnan(b):
                ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", color=TEXT_2)
                continue
            cell(i, j, b, x, bold=(tk, q) in flagged)
        ax.text(4.12, i + 0.5, f"{overall[tk]:.0f}%", ha="left", va="center", fontsize=9,
                color=TEXT)

    y = n + 0.4   # market-wide reference row
    for j, q in enumerate(QS):
        cell(y, j, pooled.loc[q, "beat_pct"], pooled.loc[q, "avg_excess_pct"])
    ax.text(4.12, y + 0.5, f"{(r.beat.mean() * 100):.0f}%", ha="left", va="center",
            fontsize=9, color=TEXT)
    ax.axhline(n + 0.2, color=GRID, lw=1)

    ax.set_xlim(0, 4.7)
    ax.set_ylim(y + 1, 0)
    ax.set_yticks(np.r_[np.arange(n) + 0.5, y + 0.5])
    ax.set_yticklabels(list(order) + [f"All {r.Ticker.nunique()} stocks"], fontsize=9, color=TEXT)
    ax.set_xticks([0.5, 1.5, 2.5, 3.5, 4.35])
    ax.set_xticklabels([Q_LABEL[q] for q in QS] + ["All\nquarters"], fontsize=9, color=TEXT)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    start = (DATA_END - pd.DateOffset(years=years) + pd.Timedelta(days=1)).strftime("%b %Y")
    fig.suptitle(f"Earnings-day beat rate by quarter: the {top} worst stocks in each quarter",
                 x=0.02, ha="left", fontsize=12, color=TEXT, y=0.995)
    fig.text(0.02, 0.965,
             f"{start} – {DATA_END:%b %Y}. Big number = share of releases where the stock beat the "
             f"market on day 0;\nsmall number = average day-0 excess return. Boxed = in that "
             f"quarter's bottom {top}. Sorted by overall beat rate.",
             ha="left", va="top", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main(args):
    rel = pd.read_csv(OUT / "quarter_releases.csv", parse_dates=["day0"])
    r, g, pooled = stats(rel, args.years)
    w = worst(g, args.top, args.years)
    csv = OUT / f"worst{args.top}_by_quarter_last{args.years}y.csv"
    w.round(2).to_csv(csv, index=False)
    png = OUT / f"worst{args.top}_by_quarter_last{args.years}y.png"
    chart(g, w, pooled, r, args.top, args.years, png)
    pd.set_option("display.width", 200)
    print(w.round(2).to_string(index=False))
    ov = worst_overall(r, args.top, args.years)
    ov_csv = OUT / f"worst{args.top}_overall_last{args.years}y.csv"
    ov.round(4).to_csv(ov_csv, index=False)
    print(f"\nworst {args.top} across all quarters:")
    print(ov.round(2).to_string(index=False))
    print(f"\nsaved {csv.name}, {png.name} and {ov_csv.name} to {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--years", type=int, default=5)
    p.add_argument("--top", type=int, default=10)
    main(p.parse_args())
