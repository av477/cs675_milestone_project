"""Best-performing stocks over the last YEARS years, with their return in each year.

Performance = total return from Adj Close (split- and dividend-adjusted), so it
includes dividends. The window ends on the last day in the data (2026-08-31) and is
cut into 12-month periods ending on that date each year (Sep-Aug years). Only stocks
with prices for the whole window are ranked.

  cagr_pct      average yearly growth: (end / start) ** (1 / YEARS) - 1
  multiple      how many times the money grew: end / start
  year columns  return in each 12-month period

Caution: the stocks are today's S&P 500 members, so the list has survivorship bias
(companies that shrank and left the index are missing). Past returns don't predict
future returns.

Input : data/clean_daily.parquet
Output: results/top_performers/top{TOP}_last{YEARS}y.csv, top{TOP}_last{YEARS}y.png
Run   : python top_performers.py [--years 10] [--top 30]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
IN = ROOT / "data" / "clean_daily.parquet"
OUT = ROOT / "results" / "top_performers"

# diverging: red (loss) <- gray (0%) -> blue (gain); colors from the project's chart palette
CMAP = LinearSegmentedColormap.from_list(
    "ret", ["#b8282a", "#ec4647", "#f5a3a3", "#efefef", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
NORM = TwoSlopeNorm(vmin=-50, vcenter=0, vmax=150)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#d9d9d9"


def yearly_returns(years):
    d = pd.read_parquet(IN, columns=["Date", "Ticker", "Adj Close"])
    px = d.pivot(index="Date", columns="Ticker", values="Adj Close").sort_index()
    end = px.index.max()
    # last trading day on or before each anniversary of the end date
    marks = [px.index[px.index <= end - pd.DateOffset(years=k)].max() for k in range(years, -1, -1)]
    pts = px.loc[marks]
    pts = pts.loc[:, pts.notna().all()]          # whole window only
    yr = pts.pct_change().iloc[1:] * 100
    # a period starts the day after the previous mark: Sep 16 - Aug 17, ...
    yr.index = [f"{a + pd.offsets.MonthBegin(1):%b %y}–\n{b:%b %y}"
                for a, b in zip(marks[:-1], marks[1:])]
    multiple = pts.iloc[-1] / pts.iloc[0]
    cagr = (multiple ** (1 / years) - 1) * 100
    return yr, cagr, multiple, marks


def chart(yr, cagr, multiple, avg_yr, avg_cagr, avg_mult, n_all, marks, path):
    tickers = list(cagr.index)
    cols = list(yr.index)
    n, m = len(tickers), len(cols)
    fig, ax = plt.subplots(figsize=(1.0 * m + 3.6, 0.38 * (n + 2) + 1.7))

    def cell(y, j, v):
        ax.add_patch(Rectangle((j + 0.03, y + 0.06), 0.94, 0.88, color=CMAP(NORM(v)), lw=0))
        label = "0%" if round(v) == 0 else f"{v:+.0f}%"
        ax.text(j + 0.5, y + 0.5, label, ha="center", va="center", fontsize=8,
                color="white" if (v <= -25 or v >= 75) else TEXT)

    for i, tk in enumerate(tickers):
        for j, c in enumerate(cols):
            cell(i, j, yr.loc[c, tk])
        ax.text(m + 0.15, i + 0.5, f"{cagr[tk]:.1f}%", ha="left", va="center", fontsize=9,
                color=TEXT, fontweight="bold")
        ax.text(m + 1.15, i + 0.5, f"{multiple[tk]:.0f}×" if multiple[tk] >= 10
                else f"{multiple[tk]:.1f}×", ha="left", va="center", fontsize=9, color=TEXT)

    y = n + 0.4   # average stock, for comparison
    for j, c in enumerate(cols):
        cell(y, j, avg_yr[c])
    ax.text(m + 0.15, y + 0.5, f"{avg_cagr:.1f}%", ha="left", va="center", fontsize=9, color=TEXT)
    ax.text(m + 1.15, y + 0.5, f"{avg_mult:.1f}×", ha="left", va="center", fontsize=9, color=TEXT)
    ax.axhline(n + 0.2, xmax=1, color=GRID, lw=1)

    ax.set_xlim(0, m + 1.9)
    ax.set_ylim(y + 1, 0)
    ax.set_yticks(np.r_[np.arange(n) + 0.5, y + 0.5])
    ax.set_yticklabels([f"{i + 1}. {t}" for i, t in enumerate(tickers)] + [f"Median of {n_all}"],
                       fontsize=9, color=TEXT)
    ax.set_xticks(list(np.arange(m) + 0.5) + [m + 0.5, m + 1.5])
    ax.set_xticklabels(cols + ["Avg per\nyear", "10-yr\ngrowth"], fontsize=7.5, color=TEXT)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    fig.suptitle(f"Top {n} stocks by growth over {len(cols)} years, with each year's return",
                 x=0.015, ha="left", fontsize=12, color=TEXT, y=0.995)
    fig.text(0.015, 0.968,
             f"{marks[0]:%b %d, %Y} – {marks[-1]:%b %d, %Y}, total return incl. dividends. Each cell "
             f"= return over that 12-month period (red = loss, blue = gain).\n'Avg per year' = "
             f"compound annual growth rate; '10-yr growth' = how many times $1 grew. Ranked by "
             f"growth among the {n_all} stocks with the full {len(cols)} years.",
             ha="left", va="top", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    yr, cagr, multiple, marks = yearly_returns(args.years)
    top = cagr.nlargest(args.top).index
    # comparison row: the median stock in each year, and the median stock's growth
    avg_yr = yr.median(axis=1)
    avg_cagr, avg_mult = cagr.median(), multiple.median()

    table = pd.DataFrame({"rank": range(1, len(top) + 1), "Ticker": top,
                          "cagr_pct": cagr[top].values, "multiple": multiple[top].values})
    year_cols = yr[top].T.reset_index(drop=True)
    year_cols.columns = [c.replace("\n", "").replace("–", "-").replace(" ", "") + "_pct"
                         for c in yr.index]
    table = pd.concat([table, year_cols], axis=1)
    table["losing_years"] = (yr[top] < 0).sum().values
    table["years_beating_median"] = yr[top].gt(avg_yr, axis=0).sum().values
    table["worst_year_pct"] = yr[top].min().values
    table["best_year_pct"] = yr[top].max().values
    csv = OUT / f"top{args.top}_last{args.years}y.csv"
    table.round(2).to_csv(csv, index=False)

    png = OUT / f"top{args.top}_last{args.years}y.png"
    chart(yr[top], cagr[top], multiple[top], avg_yr, avg_cagr, avg_mult, len(cagr), marks, png)

    pd.set_option("display.width", 250)
    print(table.round(1).to_string(index=False))
    print(f"\nmedian of {len(cagr)} stocks: {avg_cagr:.1f}% a year, {avg_mult:.1f}x")
    print(f"saved {csv.name} and {png.name} to {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--top", type=int, default=30)
    main(p.parse_args())
