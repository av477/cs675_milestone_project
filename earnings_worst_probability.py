"""How likely is each "worst on earnings day" stock to lag the market again?

Takes every stock-quarter in the 5-year or 10-year bottom-10 lists
(earnings_worst_by_quarter.py) and rates it with all 10 years of releases
(Sep 2016 - Aug 2026):

  lag_rate        share of past releases in that quarter where it lagged the market
  p_chance        chance of a lag rate this high if the stock were really a coin flip
                  (binomial test against that quarter's market-wide beat rate)
  q_value         p_chance adjusted for testing all ~920 stock-quarters
                  (Benjamini-Hochberg false discovery rate)
  both_halves     lagged on average in 2016-21 AND in 2021-26
  prob_lag_next   probability it lags the market on its next release in that quarter.
                  Empirical Bayes: each stock-quarter's average excess return is shrunk
                  toward the market-wide average by how much stock-quarters really
                  differ (estimated from all 924 of them), then turned into a
                  probability using the stock's own day-to-day spread.

Rows are sorted by rating, then by p_chance (strongest evidence first).

Rating:
  stronger  lagged in both halves and p_chance < 0.05
  moderate  one of the two
  weak      neither (most likely luck)

Input : results/earnings_event_study/quarter_releases.csv, worst10_by_quarter_last{5,10}y.csv
Output: results/earnings_event_study/worst_probability.csv, worst_probability.png
Run   : python earnings_worst_probability.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "earnings_event_study"
SPLIT = pd.Timestamp("2021-08-31")
RATING_COLOR = {"stronger": "#1757ac", "moderate": "#519ced", "weak": "#9c9c9c"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def cell_stats(r):
    return (r.groupby(["Ticker", "Q"])
             .agg(releases=("beat", "size"), beats=("beat", "sum"),
                  avg_excess=("day0_excess", "mean"), sd=("day0_excess", "std"))
             .reset_index())


def bh(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def rate(r):
    g = cell_stats(r)
    g = g[g.releases >= 3].copy()

    # chance of lagging this often if the stock were a coin flip (market-wide rate)
    base = r.groupby("Q").beat.mean()
    g["p_chance"] = [stats.binom.cdf(k, n, base[q]) for k, n, q in zip(g.beats, g.releases, g.Q)]
    g["q_value"] = bh(g.p_chance)

    # empirical Bayes shrinkage of the average excess return
    se2 = g.sd ** 2 / g.releases
    mu0 = np.average(g.avg_excess, weights=g.releases)
    tau2 = max(g.avg_excess.var() - se2.mean(), 1e-10)   # real spread between stock-quarters
    w = tau2 / (tau2 + se2)
    g["avg_excess_shrunk"] = mu0 + w * (g.avg_excess - mu0)
    g["weight_on_own_history"] = w
    g["prob_lag_next"] = stats.norm.cdf(-g.avg_excess_shrunk / np.sqrt(g.sd ** 2 + w * se2))

    halves = (r.assign(half=np.where(r.day0 <= SPLIT, "h1", "h2"))
                .groupby(["Ticker", "Q", "half"]).day0_excess.mean().unstack())
    g = g.merge(halves.rename(columns={"h1": "avg_excess_2016_21", "h2": "avg_excess_2021_26"}),
                left_on=["Ticker", "Q"], right_index=True, how="left")
    g["lag_rate"] = 1 - g.beats / g.releases
    return g, mu0, np.sqrt(tau2)


def out_of_sample(r):
    """Does the bottom of 2016-21 still lag in 2021-26?"""
    h1, h2 = cell_stats(r[r.day0 <= SPLIT]), cell_stats(r[r.day0 > SPLIT])
    j = h1[h1.releases >= 3].merge(h2, on=["Ticker", "Q"], suffixes=("", "_2"))
    j["lag2"] = 1 - j.beats_2 / j.releases_2
    worst = j.nsmallest(40, "avg_excess")
    both = worst.releases_2.sum()
    lag = (worst.releases_2 - worst.beats_2).sum() / both
    se = np.sqrt(0.5 * 0.5 / both)
    return {"worst40_lag_2021_26": lag, "all_lag_2021_26": 1 - j.beats_2.sum() / j.releases_2.sum(),
            "worst40_excess_2021_26": worst.avg_excess_2.mean(), "releases": int(both), "se": se}


def chart(t, path):
    t = t.iloc[::-1]   # strongest evidence at the top
    n = len(t)
    fig, ax = plt.subplots(figsize=(8.2, 0.27 * n + 1.9))
    y = np.arange(n)
    for yi, (_, row) in zip(y, t.iterrows()):
        c = RATING_COLOR[row.rating]
        ax.plot([row.lag_rate * 100, row.prob_lag_next * 100], [yi, yi], color=GRID, lw=2, zorder=1)
        ax.scatter(row.lag_rate * 100, yi, s=36, facecolor="white", edgecolor=c, lw=1.6, zorder=2)
        ax.scatter(row.prob_lag_next * 100, yi, s=48, color=c, edgecolor="white", lw=1.2, zorder=3)
        ax.text(101.5, yi, f"{row.prob_lag_next * 100:.0f}%", va="center", fontsize=8, color=TEXT)
    ax.axvline(50, color=TEXT_2, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{tk}  {q}" for tk, q in zip(t.Ticker, t.Q)], fontsize=8, color=TEXT)
    ax.set_xlim(20, 100)
    ax.set_ylim(-0.8, n - 0.2)
    ax.set_xlabel("Chance of lagging the market on an earnings day (%)", fontsize=9, color=TEXT)
    ax.tick_params(length=0, labelsize=8, colors=TEXT)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Line2D([], [], marker="o", ls="", color=RATING_COLOR[k], markersize=7, label=k)
               for k in RATING_COLOR]
    handles += [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=TEXT_2,
                       markersize=6, label="past lag rate (10 yrs)")]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True, framealpha=1,
              edgecolor=GRID, title="Rating  (filled = next release)", title_fontsize=8)
    fig.suptitle("How likely are the worst earnings-day stocks to lag again?",
                 x=0.02, ha="left", fontsize=12, color=TEXT, y=0.995)
    fig.text(0.02, 0.968,
             "Hollow = how often it lagged in that quarter, Sep 2016 – Aug 2026. Filled = estimated "
             "chance it lags\non its next release there, after adjusting for luck. Dashed line = "
             "coin flip.", ha="left", va="top", fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    r = pd.read_csv(OUT / "quarter_releases.csv", parse_dates=["day0"])
    g, mu0, tau = rate(r)
    lists = []
    for y in (5, 10):
        w = pd.read_csv(OUT / f"worst10_by_quarter_last{y}y.csv")[["Q", "Ticker", "rank"]]
        lists.append(w.rename(columns={"rank": f"rank_{y}y"}))
    sel = lists[0].merge(lists[1], on=["Q", "Ticker"], how="outer")
    t = sel.merge(g, on=["Ticker", "Q"], how="left")

    lagged_both = (t.avg_excess_2016_21 < 0) & (t.avg_excess_2021_26 < 0)
    unlikely = t.p_chance < 0.05
    t["both_halves"] = lagged_both
    t["rating"] = np.select([lagged_both & unlikely, lagged_both | unlikely],
                            ["stronger", "moderate"], "weak")
    # strongest evidence first: rating, then how unlikely the lag rate is by chance
    t["_r"] = t.rating.map({"stronger": 0, "moderate": 1, "weak": 2})
    t = t.sort_values(["_r", "p_chance", "avg_excess"]).drop(columns="_r")

    cols = ["Ticker", "Q", "rating", "prob_lag_next", "lag_rate", "releases", "beats",
            "avg_excess", "avg_excess_shrunk", "avg_excess_2016_21", "avg_excess_2021_26",
            "both_halves", "p_chance", "q_value", "rank_5y", "rank_10y"]
    out = t[cols].copy()
    for c in ["prob_lag_next", "lag_rate", "avg_excess", "avg_excess_shrunk",
              "avg_excess_2016_21", "avg_excess_2021_26"]:
        out[c] = (out[c] * 100).round(2)
    out[["p_chance", "q_value"]] = out[["p_chance", "q_value"]].round(4)
    out.to_csv(OUT / "worst_probability.csv", index=False)
    chart(t, OUT / "worst_probability.png")

    oos = out_of_sample(r)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False))
    print(f"\nreal spread of average excess return between stock-quarters: {tau * 100:.2f}% "
          f"(market-wide mean {mu0 * 100:+.2f}%)")
    print(f"smallest q-value: {g.q_value.min():.3f} (of {len(g)} stock-quarters)")
    print(f"out of sample: the 40 worst stock-quarters of 2016-21 lagged on "
          f"{oos['worst40_lag_2021_26']:.1%} of their {oos['releases']} releases in 2021-26 "
          f"(all stock-quarters: {oos['all_lag_2021_26']:.1%}, +/-{oos['se']:.1%} standard error); "
          f"average excess {oos['worst40_excess_2021_26'] * 100:+.2f}%")
    print(f"ratings: {out.rating.value_counts().to_dict()}")
    print(f"saved worst_probability.csv and worst_probability.png to {OUT}")


if __name__ == "__main__":
    main()
