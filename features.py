"""Step 2: build features and the prediction target from the clean daily table.

Every feature only uses information available at the close of day t.
Target = the stock's return from close t to close t+1 (Adj Close), minus the
average return of all stocks that day ("excess return"). So the models try to
answer: which stocks will beat the market tomorrow?

Features are converted to cross-sectional ranks each day (-0.5 .. +0.5), so every
day looks alike to the models and outliers / price levels do not matter.

Input : data/clean_daily.parquet
Output: data/features.parquet
Run   : python features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
IN = DATA / "clean_daily.parquet"
OUT = DATA / "features.parquet"

FEATURES = [
    "r1",          # today's return (short-term reversal)
    "r5",          # 1-week return
    "r21",         # 1-month return
    "r63",         # 3-month return
    "mom_12_1",    # 12-month momentum, skipping the latest month
    "vol21",       # 1-month volatility of daily returns
    "vol63",       # 3-month volatility
    "ma_gap21",    # price vs its 21-day average
    "ma_gap200",   # price vs its 200-day average
    "volu_ratio",  # today's volume vs its 21-day average (log)
    "hl_range",    # (High - Low) / Close: intraday range
    "max_ret21",   # biggest daily return in the past month ("lottery" effect)
]


def main():
    df = pd.read_parquet(IN).sort_values(["Ticker", "Date"]).reset_index(drop=True)
    g = df.groupby("Ticker", sort=False)
    px = df["Adj Close"]

    f = pd.DataFrame({"Date": df.Date, "Ticker": df.Ticker})
    f["r1"] = df["ret"]
    for n in (5, 21, 63):
        f[f"r{n}"] = px / g["Adj Close"].shift(n) - 1
    f["mom_12_1"] = g["Adj Close"].shift(21) / g["Adj Close"].shift(252) - 1
    f["vol21"] = g["ret"].transform(lambda s: s.rolling(21, min_periods=15).std())
    f["vol63"] = g["ret"].transform(lambda s: s.rolling(63, min_periods=40).std())
    f["ma_gap21"] = px / g["Adj Close"].transform(lambda s: s.rolling(21, min_periods=15).mean()) - 1
    f["ma_gap200"] = px / g["Adj Close"].transform(lambda s: s.rolling(200, min_periods=150).mean()) - 1
    avg_vol = g["Volume"].transform(lambda s: s.rolling(21, min_periods=15).mean())
    f["volu_ratio"] = np.log((df.Volume + 1) / (avg_vol + 1))
    f["hl_range"] = (df.High - df.Low) / df.Close
    f["max_ret21"] = g["ret"].transform(lambda s: s.rolling(21, min_periods=15).max())

    # target: next day's return (t -> t+1), raw and market-excess
    f["fwd_ret"] = g["ret"].shift(-1)
    f = f.dropna(subset=["fwd_ret"])
    f["y"] = f["fwd_ret"] - f.groupby("Date")["fwd_ret"].transform("mean")

    # cross-sectional rank transform: -0.5 (lowest that day) .. +0.5 (highest)
    ranks = f.groupby("Date")[FEATURES].rank(pct=True) - 0.5
    f[FEATURES] = ranks.fillna(0.0).astype("float32")   # missing (new stocks) -> neutral

    f = f.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    f.to_parquet(OUT, index=False)
    print(f"rows: {len(f):,}  features: {len(FEATURES)}  dates: {f.Date.min().date()} -> {f.Date.max().date()}")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
