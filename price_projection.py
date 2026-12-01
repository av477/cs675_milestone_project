"""Project stock prices 1, 5 and 10 years ahead, with a range, and check the method
against what really happened.

Why not the backtest models? They rank stocks for the next day and have an
out-of-sample R^2 of about 0, so they cannot say where a price will be in years.
For long horizons this script uses the standard statistical model of stock prices
(a random walk with drift, i.e. log-normal prices):

    log(P_T / P_0) ~ Normal(g * T,  sigma^2 * T  +  var(g) * T^2)

  sigma  yearly volatility: half the full history, half the last 3 years.
  var(g) the uncertainty about the growth rate g itself, which widens the range
         at long horizons.

Two ways to choose each stock's growth rate g are compared:

  own     each stock's OWN past growth rate (and its sampling error se^2),
          i.e. "the future looks like this stock's past".
  shrunk  the stock's own history pulled toward the average stock
          (empirical Bayes / James-Stein):
              g = w * g_stock + (1 - w) * g_all,   w = tau^2 / (tau^2 + se^2)
          tau^2 = how much true growth really differs between stocks,
          se    = sampling error of the stock's own estimate (sigma / sqrt(years)).

Prices use Close (split-adjusted, NOT dividend-adjusted), so the projection is the
share price itself, without dividends.

Validation: each method is fitted with data only up to 1, 5 and 10 years before
the last date, for every stock, and its ranges are compared with the actual last
price. An honest 80% range should contain the actual price about 80% of the time.

Input : data/clean_daily.parquet  (last date 2026-08-31)
Output: results/price_projection/
          projections_own_history.csv, validation_detail_own_history.csv,
          projection_fan_own_history.png                                   (own history)
          projections.csv, validation_detail.csv, projection_fan.png       (shrunk)
          validation_summary.csv                                           (both methods)
Run   : python price_projection.py [--tickers AAPL MSFT ...] [--methods own shrunk]
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "price_projection"

DEFAULT_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "JPM", "XOM", "JNJ", "KO", "BRK-B"]
HORIZONS = [1, 5, 10]                       # years
QUANTILES = {"p10": 0.10, "p25": 0.25, "median": 0.50, "p75": 0.75, "p90": 0.90}
TRADING_DAYS = 252
RECENT_YEARS = 3
MIN_YEARS = 3                               # need this much history to estimate a stock

METHODS = {
    "own": {"g": "g_own", "g_var": "g_own_var", "suffix": "_own_history",
            "label": "each stock's own past growth"},
    "shrunk": {"g": "g", "g_var": "g_var", "suffix": "",
               "label": "own history shrunk toward the average stock"},
}


def load_log_returns() -> pd.DataFrame:
    d = pd.read_parquet(DATA / "clean_daily.parquet", columns=["Date", "Ticker", "Close"])
    d = d.sort_values(["Ticker", "Date"])
    d["lr"] = np.log(d.Close / d.groupby("Ticker").Close.shift())
    return d


def estimate(d: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """Per-stock growth (own and shrunk), volatility and last price, using data up to `asof`."""
    h = d[d.Date <= asof].dropna(subset=["lr"])
    recent = h[h.Date > asof - pd.DateOffset(years=RECENT_YEARS)]
    s = h.groupby("Ticker").agg(n=("lr", "size"), mean=("lr", "mean"), sd=("lr", "std"))
    s["sd_recent"] = recent.groupby("Ticker").lr.std()
    s = s[s.n >= MIN_YEARS * TRADING_DAYS]
    s["last_price"] = d[d.Date <= asof].groupby("Ticker").Close.last()
    s = s[d[d.Date == d[d.Date <= asof].Date.max()].groupby("Ticker").size().reindex(s.index).notna()]

    years = s.n / TRADING_DAYS
    s["g_own"] = s["mean"] * TRADING_DAYS
    s["sigma"] = 0.5 * s.sd * np.sqrt(TRADING_DAYS) + 0.5 * s.sd_recent.fillna(s.sd) * np.sqrt(TRADING_DAYS)
    s["se"] = s.sd * np.sqrt(TRADING_DAYS) / np.sqrt(years)
    s["g_own_var"] = s.se**2                    # uncertainty if we trust the stock's own history

    # Empirical Bayes: true growth varies across stocks by tau^2; the observed spread
    # also includes each estimate's sampling noise se^2.
    g_all = np.average(s.g_own, weights=1 / s.se**2)
    tau2 = max(s.g_own.var() - (s.se**2).mean(), 1e-6)
    s["w"] = tau2 / (tau2 + s.se**2)
    s["g"] = s.w * s.g_own + (1 - s.w) * g_all
    s["g_var"] = s.w * s.se**2                  # remaining uncertainty about the shrunk g
    s.attrs.update(g_all=g_all, tau=np.sqrt(tau2))
    return s


def quantile_prices(s: pd.DataFrame, years: float, method: str) -> pd.DataFrame:
    m = METHODS[method]
    mean = s[m["g"]] * years
    sd = np.sqrt(s.sigma**2 * years + s[m["g_var"]] * years**2)
    return pd.DataFrame({k: s.last_price * np.exp(mean + norm.ppf(q) * sd) for k, q in QUANTILES.items()})


def validate(d: pd.DataFrame, end: pd.Timestamp, method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit at end - H years, compare with the actual price at `end`, for every stock."""
    actual = d[d.Date == end].set_index("Ticker").Close
    rows = []
    for h in HORIZONS:
        asof = d.Date[d.Date <= end - pd.DateOffset(years=h)].max()
        s = estimate(d, asof)
        q = quantile_prices(s, (end - asof).days / 365.25, method).join(actual.rename("actual"), how="inner")
        q["horizon_years"] = h
        q["asof"] = asof.date()
        q["start_price"] = s.last_price
        q["in_80"] = q.actual.between(q.p10, q.p90)
        q["in_50"] = q.actual.between(q.p25, q.p75)
        q["above_median"] = q.actual > q["median"]
        # size of the miss in log terms: 0.69 means off by a factor of 2
        q["abs_log_error"] = np.abs(np.log(q.actual / q["median"]))
        rows.append(q.reset_index())
    detail = pd.concat(rows, ignore_index=True)
    summary = (detail.groupby("horizon_years")
               .agg(stocks=("Ticker", "size"), asof=("asof", "first"),
                    inside_80pct_range=("in_80", "mean"), inside_50pct_range=("in_50", "mean"),
                    above_median=("above_median", "mean"),
                    median_actual_vs_predicted=("actual", lambda a: np.median(
                        a / detail.loc[a.index, "median"])),
                    median_abs_log_error=("abs_log_error", "median")))
    for c in ["inside_80pct_range", "inside_50pct_range", "above_median"]:
        summary[c] = (100 * summary[c]).round(1)
    for c in ["median_actual_vs_predicted", "median_abs_log_error"]:
        summary[c] = summary[c].round(3)
    summary.insert(0, "method", method)
    return summary, detail


def fan_chart(d, s, tickers, end, path, method):
    fig, axes = plt.subplots(2, 5, figsize=(22, 9))
    for ax, tk in zip(axes.flat, tickers):
        hist = d[(d.Ticker == tk) & (d.Date > end - pd.DateOffset(years=10))]
        ax.plot(hist.Date, hist.Close, color="#1d2433", lw=1)
        t = np.linspace(0, 10, 121)
        dates = [end + pd.Timedelta(days=365.25 * x) for x in t]
        row = s.loc[[tk]]
        qs = pd.concat([quantile_prices(row, max(x, 1e-6), method).iloc[0] for x in t], axis=1).T
        ax.fill_between(dates, qs.p10, qs.p90, color="#2f5bd3", alpha=0.15, label="80% range")
        ax.fill_between(dates, qs.p25, qs.p75, color="#2f5bd3", alpha=0.30, label="50% range")
        ax.plot(dates, qs["median"], color="#2f5bd3", lw=2, label="median")

        # current price: dashed reference line across the projection, and a labelled dot
        now = row.last_price.iloc[0]
        ax.axhline(now, color="#c05621", lw=1, ls="--", alpha=0.8, label="current price")
        ax.plot([end], [now], "o", color="#c05621", ms=6, zorder=5)
        ax.annotate(f"now ${now:,.0f}", (end, now), xytext=(-8, 8), textcoords="offset points",
                    ha="right", fontsize=8, fontweight="bold", color="#c05621")

        # median price and % change at 1, 5 and 10 years
        # (1y above the point, 5y below it, 10y to its right, so the labels don't overlap)
        placement = {1: ((0, 9), "center", "bottom"), 5: ((0, -9), "center", "top"),
                     10: ((7, 0), "left", "center")}
        for h in HORIZONS:
            med = quantile_prices(row, h, method)["median"].iloc[0]
            when = end + pd.DateOffset(years=h)
            ax.plot([when], [med], "o", color="#2f5bd3", ms=4, zorder=5)
            offset, ha, va = placement.get(h, ((0, 9), "center", "bottom"))
            ax.annotate(f"{h}y ${med:,.0f}\n({100 * (med / now - 1):+.0f}%)", (when, med),
                        xytext=offset, textcoords="offset points", ha=ha, va=va, fontsize=7,
                        color="#1e3a8a", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        ax.set_xlim(end - pd.DateOffset(years=10), end + pd.DateOffset(years=14))

        ax.set_yscale("log")
        ax.set_title(f"{tk}  (current price ${now:,.2f})")
        ax.grid(alpha=0.3, which="both")
    axes.flat[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Projected share price from {end.date()} using {METHODS[method]['label']}: "
                 "median with 50% and 80% ranges (log scale)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def project(s, tickers, end, method) -> pd.DataFrame:
    m = METHODS[method]
    rows = []
    for tk in tickers:
        st = s.loc[tk]
        for h in HORIZONS:
            q = quantile_prices(s.loc[[tk]], h, method).iloc[0]
            rows.append({"Ticker": tk, "method": method, "price_now": st.last_price,
                         "horizon_years": h, "target_date": (end + pd.DateOffset(years=h)).date(),
                         **q.to_dict(),
                         "median_cagr_pct": 100 * np.expm1(st[m["g"]]),
                         "own_history_cagr_pct": 100 * np.expm1(st.g_own),
                         "history_years": st.n / TRADING_DAYS,
                         "weight_on_own_history": 1.0 if method == "own" else st.w,
                         "volatility_pct": 100 * st.sigma})
    proj = pd.DataFrame(rows)
    # % change from today's price for every projected level
    for k in QUANTILES:
        proj[f"{k}_change_pct"] = 100 * (proj[k] / proj.price_now - 1)
    return proj


def print_table(proj, tickers):
    wide = proj.pivot(index="Ticker", columns="horizon_years", values=["p10", "median", "p90"]).reindex(tickers)
    first = proj.drop_duplicates("Ticker").set_index("Ticker").reindex(tickers)
    tab = pd.DataFrame({"now": first.price_now, "growth %/yr": first.median_cagr_pct})
    for h in HORIZONS:
        med, lo, hi = wide[("median", h)], wide[("p10", h)], wide[("p90", h)]
        tab[f"{h}y median"] = [f"{m:,.0f} ({100 * (m / n - 1):+.0f}%)" for m, n in zip(med, tab.now)]
        tab[f"{h}y 80% range"] = [f"{100 * (a / n - 1):+.0f}% to {100 * (b / n - 1):+.0f}%"
                                  for a, b, n in zip(lo, hi, tab.now)]
    print(tab.round(1).to_string())


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    d = load_log_returns()
    end = d.Date.max()
    s = estimate(d, end)
    missing = [t for t in args.tickers if t not in s.index]
    if missing:
        raise SystemExit(f"not enough data for: {missing}")
    print(f"as of {end.date()}: average stock grows {100 * np.expm1(s.attrs['g_all']):.1f}%/yr "
          f"(price only); spread of true growth across stocks tau = {100 * s.attrs['tau']:.1f} pts")

    summaries = []
    for method in args.methods:
        suffix = METHODS[method]["suffix"]
        proj = project(s, args.tickers, end, method)
        proj.round(3).to_csv(OUT / f"projections{suffix}.csv", index=False)
        summary, detail = validate(d, end, method)
        summaries.append(summary)
        detail.round(3).to_csv(OUT / f"validation_detail{suffix}.csv", index=False)
        fan_chart(d, s, args.tickers, end, OUT / f"projection_fan{suffix}.png", method)
        print(f"\n=== {method}: {METHODS[method]['label']} ===")
        print_table(proj, args.tickers)

    comparison = pd.concat(summaries).reset_index()
    comparison.to_csv(OUT / "validation_summary.csv", index=False)
    print("\nhow each method did in the past (all stocks):\n", comparison.to_string(index=False))
    print(f"\nsaved to {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    main(p.parse_args())
