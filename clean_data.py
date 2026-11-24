"""Step 1: clean the S&P 500 daily data.

Rules:
  - Use Adj Close (split- and dividend-adjusted) for every return.
  - Treat prices of 0 as missing.
  - Remove suspicious tickers (CICC: a flat ~$25 security that only starts in 2026).
  - Keep data from 2000 onward, when enough stocks exist (~180 per day).
    Also drop any date with too few tickers (an incomplete trading day).

Input : data/master_stock_data.csv  (Kaggle: parsalatifi/s-and-p-500-us-stock-market-data)
Output: data/clean_daily.parquet    (one row per Date x Ticker, plus a daily return column)

Run:  python clean_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
RAW = DATA / "master_stock_data.csv"
OUT = DATA / "clean_daily.parquet"

START_DATE = "2000-01-01"
SUSPICIOUS_TICKERS = ["CICC"]
MIN_TICKERS_PER_DAY = 100          # drop dates that are clearly incomplete
PRICE_COLS = ["Open", "High", "Low", "Close", "Adj Close"]


def main():
    df = pd.read_csv(RAW, parse_dates=["Date"])
    print(f"raw rows: {len(df):,}  tickers: {df.Ticker.nunique()}")

    # 1. Prices of 0 count as missing
    n_zero = int((df[PRICE_COLS] == 0).sum().sum())
    df[PRICE_COLS] = df[PRICE_COLS].replace(0, np.nan)
    print(f"zero prices set to missing: {n_zero}")

    # 2. Remove suspicious tickers
    n = len(df)
    df = df[~df.Ticker.isin(SUSPICIOUS_TICKERS)]
    print(f"removed suspicious tickers {SUSPICIOUS_TICKERS}: {n - len(df):,} rows")

    # 3. Keep 2000 onward
    n = len(df)
    df = df[df.Date >= START_DATE]
    print(f"removed rows before {START_DATE}: {n - len(df):,}")

    # 4. Adj Close is what every return uses, so a row without it is unusable
    n = len(df)
    df = df.dropna(subset=["Adj Close"])
    print(f"removed rows with missing Adj Close: {n - len(df):,}")

    # 5. Drop incomplete trading days (too few tickers reported)
    counts = df.groupby("Date").Ticker.transform("nunique")
    bad_days = sorted(df.loc[counts < MIN_TICKERS_PER_DAY, "Date"].dt.date.unique())
    n = len(df)
    df = df[counts >= MIN_TICKERS_PER_DAY]
    print(f"removed incomplete days {bad_days}: {n - len(df):,} rows")

    # 6. Sort, de-duplicate, and compute the daily return from Adj Close
    df = (df.sort_values(["Ticker", "Date"])
            .drop_duplicates(["Date", "Ticker"])
            .reset_index(drop=True))
    df["ret"] = df.groupby("Ticker")["Adj Close"].pct_change(fill_method=None)

    df.to_parquet(OUT, index=False)

    per_day = df.groupby("Date").Ticker.nunique()
    print("\n=== clean table ===")
    print(f"rows: {len(df):,}   tickers: {df.Ticker.nunique()}")
    print(f"dates: {df.Date.min().date()} -> {df.Date.max().date()}  ({per_day.size:,} trading days)")
    print(f"tickers per day: min {per_day.min()}, median {int(per_day.median())}, max {per_day.max()}")
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
