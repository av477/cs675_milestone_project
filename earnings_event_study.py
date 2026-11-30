"""Event study: how did a few stocks trade around their earnings releases?

For each earnings release (from earnings.py), day 0 = the first close that knows
the news (the next day for after-close releases). Returns use Adj Close; "excess"
= the stock's return minus the average return of all stocks that day.

Three simple trades are tested on every release:
  1. Hold through earnings : buy at the close before day 0, sell at the day-0 close.
  2. Follow the reaction   : at the day-0 close, go long if the day-0 excess return was
                             positive, short if negative; hold 20 trading days
                             (post-earnings drift).
  3. Fade the reaction     : the opposite of 2 (bet the move reverses).
Trades 2 and 3 are measured in excess returns (market move removed), and each
trade pays 10 bps round trip.

Input : data/clean_daily.parquet, data/earnings_dates.parquet
Output: results/earnings_event_study/{summary.csv, events.csv, car.png, reaction.png}
Run   : python earnings_event_study.py [--tickers AAPL MSFT NVDA JPM XOM]
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "earnings_event_study"

DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "JPM", "XOM"]
PRE, POST = 5, 20           # event window: 5 days before .. 20 days after
DRIFT_DAYS = 20
COST = 0.0010               # 10 bps round trip


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    daily = pd.read_parquet(DATA / "clean_daily.parquet", columns=["Date", "Ticker", "ret"])
    daily["xret"] = daily.ret - daily.groupby("Date").ret.transform("mean")
    dates = np.sort(daily.Date.unique())
    idx = pd.Series(np.arange(len(dates)), index=dates)

    events = pd.read_parquet(DATA / "earnings_dates.parquet")
    events = events[events.Ticker.isin(args.tickers)]

    rows, paths = [], {}
    for tk in args.tickers:
        d = daily[daily.Ticker == tk].set_index("Date")
        ret = d.ret.reindex(dates)
        xret = d.xret.reindex(dates)
        for _, ev in events[events.Ticker == tk].iterrows():
            i0 = idx[ev.known_date]
            if i0 - PRE - 1 < 0 or i0 + POST >= len(dates):
                continue
            window = xret.iloc[i0 - PRE: i0 + POST + 1].values
            if np.isnan(window).any():
                continue
            r0, x0 = ret.iloc[i0], xret.iloc[i0]
            drift = xret.iloc[i0 + 1: i0 + 1 + DRIFT_DAYS]
            drift_ret = float(np.prod(1 + drift) - 1)
            side = np.sign(x0)
            rows.append(dict(
                Ticker=tk, day0=ev.known_date.date(), after_close=ev.after_close,
                day0_ret=r0, day0_excess=x0,
                abs_day0_vs_normal=abs(r0) / ret.iloc[i0 - 60:i0 - PRE].abs().mean(),
                hold_through=r0 - COST,
                follow_reaction=side * drift_ret - COST,
                fade_reaction=-side * drift_ret - COST,
                drift_20d_excess=drift_ret))
            car = np.concatenate([[0], np.cumsum(window)])  # starts at 0 before day -5
            paths.setdefault(tk, []).append((car, x0))

    ev = pd.DataFrame(rows)
    ev.to_csv(OUT / "events.csv", index=False)

    def summarize(g):
        return pd.Series({
            "releases": len(g),
            "first": g.day0.min(), "last": g.day0.max(),
            "avg_day0_return_%": 100 * g.day0_ret.mean(),
            "avg_abs_day0_move_%": 100 * g.day0_ret.abs().mean(),
            "move_vs_normal_day_x": g.abs_day0_vs_normal.median(),
            "day0_up_%": 100 * (g.day0_ret > 0).mean(),
            "day0_beat_market_%": 100 * (g.day0_excess > 0).mean(),
            "best_day0_%": 100 * g.day0_ret.max(),
            "worst_day0_%": 100 * g.day0_ret.min(),
            "hold_through_avg_%": 100 * g.hold_through.mean(),
            "hold_through_win_%": 100 * (g.hold_through > 0).mean(),
            "follow_reaction_avg_%": 100 * g.follow_reaction.mean(),
            "follow_reaction_win_%": 100 * (g.follow_reaction > 0).mean(),
            "fade_reaction_avg_%": 100 * g.fade_reaction.mean(),
        })

    summary = ev.groupby("Ticker").apply(summarize).reindex(args.tickers)
    summary.loc["ALL 5"] = summarize(ev)
    summary.to_csv(OUT / "summary.csv")
    pd.set_option("display.width", 250)
    print(summary.round(2).T.to_string())

    # ---- chart 1: average cumulative excess return around day 0, split by reaction sign
    t = np.arange(-PRE - 1, POST + 1)
    fig, axes = plt.subplots(1, len(args.tickers), figsize=(4 * len(args.tickers), 4), sharey=True)
    for ax, tk in zip(np.atleast_1d(axes), args.tickers):
        car = np.array([p[0] for p in paths[tk]])
        x0 = np.array([p[1] for p in paths[tk]])
        for mask, color, label in [(x0 > 0, "#2f855a", "beat on day 0"), (x0 <= 0, "#c53030", "lagged on day 0")]:
            if mask.any():
                ax.plot(t, 100 * car[mask].mean(axis=0), color=color, lw=2, label=f"{label} ({mask.sum()})")
        ax.axvline(0, color="k", lw=.8, ls="--"); ax.axhline(0, color="k", lw=.5)
        ax.set_title(tk); ax.set_xlabel("trading days from earnings (day 0)"); ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("avg cumulative excess return (%)")
    fig.suptitle("Average stock move vs the market around earnings, split by day-0 reaction")
    fig.tight_layout(); fig.savefig(OUT / "car.png", dpi=130)

    # ---- chart 2: every day-0 reaction over time
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for tk in args.tickers:
        g = ev[ev.Ticker == tk]
        ax.scatter(pd.to_datetime(g.day0), 100 * g.day0_ret, s=14, label=tk, alpha=.8)
    ax.axhline(0, color="k", lw=.6); ax.grid(alpha=.3)
    ax.set_ylabel("day-0 return (%)"); ax.set_title("Stock return on each earnings reaction day")
    ax.legend(ncol=len(args.tickers), fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "reaction.png", dpi=130)
    print(f"\nsaved to {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    main(p.parse_args())
