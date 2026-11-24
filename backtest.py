"""Step 3: walk-forward K-fold backtest of several models.

Why not ordinary K-fold?
  Ordinary K-fold shuffles rows, so a model trains on 2015 and is tested on 2008.
  With stock data that leaks the future into training and makes results look
  better than they really are (see the "leakage demo" at the end of the report).

What we do instead (time-ordered K-fold, "walk-forward"):
  - Split all trading days into K + 1 = 11 consecutive blocks.
  - Fold k (k = 1..10): train on blocks 0..k-1, test on block k.
    So every test block is tested once, always with a model that only saw the past.
  - A 5-day "embargo" is removed from the end of each training window so the
    training targets never overlap the test period.
  - Tuning values (lambda for Ridge / Lasso, C for Logistic, number of trees for
    LightGBM) are picked inside each training window: train on the first 80% of
    it, validate on the last 20%, keep the best value, refit on the whole window.
  - Results from the 10 test folds are averaged.

Trading backtest used to score each model on every test day:
  rank stocks by the model's prediction, buy the top 10%, short the bottom 10%
  (equal weight), hold one day. Costs: 5 bps per unit of turnover.

Input : data/features.parquet
Output: results/fold_metrics.csv, results/summary.csv, results/daily_returns.csv,
        results/*.png, models/*.joblib
Run   : python backtest.py            (add --leak-demo to also run shuffled K-fold)
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from features import FEATURES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
DATA, RES, MOD = ROOT / "data", ROOT / "results", ROOT / "models"
K = 10
EMBARGO_DAYS = 5
QUANTILE = 0.10          # long top 10%, short bottom 10%
COST_BPS = 5             # cost per unit of turnover
SEED = 42
TRADING_DAYS = 252


# ----------------------------------------------------------------- metrics
def daily_ic(df, col):
    """Mean daily Spearman correlation between prediction and realised excess return."""
    r = df[["Date"]].copy()
    r["p"] = df.groupby("Date")[col].rank()
    r["y"] = df.groupby("Date")["y"].rank()
    r["p"] -= r.groupby("Date")["p"].transform("mean")
    r["y"] -= r.groupby("Date")["y"].transform("mean")
    s = (r.assign(py=r.p * r.y, pp=r.p ** 2, yy=r.y ** 2)
           .groupby("Date")[["py", "pp", "yy"]].sum())
    return s.py / np.sqrt(s.pp * s.yy)


def long_short(df, col):
    """Daily gross & net returns of the top-minus-bottom decile portfolio."""
    pct = df.groupby("Date")[col].rank(pct=True, method="first")
    w = pd.Series(0.0, index=df.index)
    long, short = pct > 1 - QUANTILE, pct <= QUANTILE
    w[long] = 1.0 / long.groupby(df.Date).transform("sum")[long]
    w[short] = -1.0 / short.groupby(df.Date).transform("sum")[short]
    gross = (w * df.fwd_ret).groupby(df.Date).sum()
    W = pd.DataFrame({"Date": df.Date, "Ticker": df.Ticker, "w": w}).pivot(
        index="Date", columns="Ticker", values="w").fillna(0.0)
    turnover = W.diff().abs().sum(axis=1)
    turnover.iloc[0] = W.iloc[0].abs().sum()
    net = gross - turnover * COST_BPS / 1e4
    return gross, net, turnover


def perf(r):
    ann_ret = r.mean() * TRADING_DAYS
    ann_vol = r.std() * np.sqrt(TRADING_DAYS)
    eq = (1 + r).cumprod()
    return dict(ann_return=ann_ret, ann_vol=ann_vol,
                sharpe=ann_ret / ann_vol if ann_vol > 0 else np.nan,
                max_drawdown=(eq / eq.cummax() - 1).min(), hit_rate=(r > 0).mean())


def score(test, pred, is_classifier=False):
    t = test[["Date", "Ticker", "y", "fwd_ret"]].copy()
    t["pred"] = pred
    ic = daily_ic(t, "pred")
    gross, net, turnover = long_short(t, "pred")
    m = dict(ic_mean=ic.mean(), ic_pos_days=(ic > 0).mean(),
             auc=roc_auc_score(t.y > 0, t.pred),
             accuracy=((t.pred > 0) == (t.y > 0)).mean(),
             turnover=turnover.mean())
    if not is_classifier:  # out-of-sample R^2 vs predicting 0 excess return
        m["r2_oos"] = 1 - ((t.y - t.pred) ** 2).sum() / (t.y ** 2).sum()
    m.update({f"gross_{k}": v for k, v in perf(gross).items()})
    m.update({f"net_{k}": v for k, v in perf(net).items()})
    return m, gross, net


# ----------------------------------------------------------------- models
def inner_split(train):
    """Time-ordered 80/20 split inside a training window, for tuning."""
    d = np.sort(train.Date.unique())
    cut = d[int(len(d) * 0.8)]
    return train[train.Date < cut], train[train.Date >= cut]


def tune(make, grid, train, target="y", classifier=False):
    tr, va = inner_split(train)
    best, best_ic = None, -np.inf
    for a in grid:
        m = make(a).fit(tr[FEATURES], tr[target])
        p = m.predict_proba(va[FEATURES])[:, 1] if classifier else m.predict(va[FEATURES])
        ic = daily_ic(va.assign(p=p), "p").mean()
        if ic > best_ic:
            best, best_ic = a, ic
    return make(best).fit(train[FEATURES], train[target]), best


def fit_ols(train):
    return LinearRegression().fit(train[FEATURES], train.y), None


def fit_ridge(train):
    return tune(lambda a: Ridge(alpha=a), [1e1, 1e3, 1e4, 1e5, 1e6, 1e7], train)


def fit_lasso(train):
    return tune(lambda a: Lasso(alpha=a, max_iter=5000), [1e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4], train)


def fit_logistic(train):
    train = train.assign(up=(train.y > 0).astype(int))
    return tune(lambda c: LogisticRegression(C=c, max_iter=500), [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
                train, target="up", classifier=True)


def fit_rf(train):
    m = RandomForestRegressor(n_estimators=60, max_depth=8, min_samples_leaf=500, max_features=0.5,
                              max_samples=min(150_000, len(train)), n_jobs=-1, random_state=SEED)
    return m.fit(train[FEATURES], train.y), None


LGB_PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_child_samples=1000,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, n_jobs=-1, verbose=-1)


def fit_lgbm(train):
    tr, va = inner_split(train)
    m = lgb.LGBMRegressor(n_estimators=600, **LGB_PARAMS)
    m.fit(tr[FEATURES], tr.y, eval_X=(va[FEATURES],), eval_y=(va.y,),
          callbacks=[lgb.early_stopping(50, verbose=False)])
    n = max(m.best_iteration_ or 50, 50)
    return lgb.LGBMRegressor(n_estimators=n, **LGB_PARAMS).fit(train[FEATURES], train.y), n


MODELS = {  # name: (fit function, is_classifier)
    "OLS Linear Regression": (fit_ols, False),
    "Ridge (L2)": (fit_ridge, False),
    "Lasso (L1)": (fit_lasso, False),
    "Logistic Regression": (fit_logistic, True),
    "Random Forest": (fit_rf, False),
    "LightGBM (Gradient Boosting)": (fit_lgbm, False),
}
RULES = {  # no-ML benchmarks: rank stocks by one feature
    "Rule: 1-week reversal (-r5)": lambda t: -t.r5,
    "Rule: 12-1 momentum": lambda t: t.mom_12_1,
}


def predict(model, X, is_classifier):
    return model.predict_proba(X)[:, 1] - 0.5 if is_classifier else model.predict(X)


# ----------------------------------------------------------------- main
def walk_forward_folds(df):
    dates = np.sort(df.Date.unique())
    blocks = np.array_split(dates, K + 1)
    for k in range(1, K + 1):
        train_end = blocks[k - 1][-1 - EMBARGO_DAYS]
        yield k, df[df.Date <= train_end], df[df.Date.isin(blocks[k])]


def leak_demo(df):
    """Ordinary shuffled K-fold, to show how much it overstates results."""
    rows = []
    for name, fit in [("Ridge (L2)", fit_ridge), ("LightGBM (Gradient Boosting)", fit_lgbm)]:
        for k, (tr_i, te_i) in enumerate(KFold(K, shuffle=True, random_state=SEED).split(df), 1):
            tr, te = df.iloc[tr_i], df.iloc[te_i]
            if name.startswith("LightGBM"):  # fixed size: inner time split is meaningless when shuffled
                m = lgb.LGBMRegressor(n_estimators=300, **LGB_PARAMS).fit(tr[FEATURES], tr.y)
            else:
                m, _ = fit(tr)
            p = m.predict(te[FEATURES])
            rows.append(dict(model=name, fold=k, ic_mean=daily_ic(te.assign(p=p), "p").mean()))
            print(f"  leak demo {name} fold {k}: IC {rows[-1]['ic_mean']:.4f}")
    return pd.DataFrame(rows)


def main(args):
    RES.mkdir(exist_ok=True)
    MOD.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA / "features.parquet")
    if args.quick:  # smoke test on 40 tickers
        df = df[df.Ticker.isin(sorted(df.Ticker.unique())[:40])].reset_index(drop=True)
    print(f"loaded {len(df):,} rows")

    fold_rows, daily = [], {}
    for k, train, test in walk_forward_folds(df):
        span = f"{test.Date.min().date()} -> {test.Date.max().date()}"
        print(f"\n=== fold {k}/{K}: train {train.Date.min().date()} -> {train.Date.max().date()} "
              f"({len(train):,} rows) | test {span} ({len(test):,} rows)")
        for name, rule in RULES.items():
            m, g, n = score(test, rule(test).values, is_classifier=True)  # rules are rankings: no R^2
            fold_rows.append(dict(model=name, fold=k, test_period=span, tuned=None, **m))
            daily.setdefault(name, []).append(n)
        for name, (fit, is_clf) in MODELS.items():
            t0 = time.time()
            model, tuned = fit(train)
            m, g, n = score(test, predict(model, test[FEATURES], is_clf), is_clf)
            fold_rows.append(dict(model=name, fold=k, test_period=span, tuned=tuned, **m))
            daily.setdefault(name, []).append(n)
            print(f"  {name:30s} IC {m['ic_mean']:+.4f}  net Sharpe {m['net_sharpe']:+.2f}  "
                  f"tuned={tuned}  ({time.time() - t0:.0f}s)")
            if k == K:  # keep the most recent model of each type (trained on all data before the last fold)
                joblib.dump(model, MOD / (name.split(" (")[0].lower().replace(" ", "_") + ".joblib"))
        # equal-weight market, for context
        mkt = test.groupby("Date").fwd_ret.mean()
        daily.setdefault("Benchmark: equal-weight market (long only)", []).append(mkt)
        fold_rows.append(dict(model="Benchmark: equal-weight market (long only)", fold=k, test_period=span,
                              **{f"net_{a}": b for a, b in perf(mkt).items()}))

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(RES / "fold_metrics.csv", index=False)

    # ---- summary: average over folds + stability + full out-of-sample series
    daily_df = pd.DataFrame({m: pd.concat(v) for m, v in daily.items()})
    daily_df.to_csv(RES / "daily_returns.csv")
    agg = folds.groupby("model").agg(
        ic_mean=("ic_mean", "mean"), ic_std=("ic_mean", "std"),
        folds_ic_positive=("ic_mean", lambda s: int((s > 0).sum())),
        auc=("auc", "mean"), accuracy=("accuracy", "mean"), r2_oos=("r2_oos", "mean"),
        gross_sharpe=("gross_sharpe", "mean"), net_sharpe=("net_sharpe", "mean"),
        net_sharpe_std=("net_sharpe", "std"),
        folds_net_sharpe_positive=("net_sharpe", lambda s: int((s > 0).sum())),
        net_ann_return=("net_ann_return", "mean"), turnover=("turnover", "mean"))
    full = pd.DataFrame({m: perf(daily_df[m].dropna()) for m in daily_df}).T.add_prefix("full_oos_")
    summary = agg.join(full).sort_values("ic_mean", ascending=False)
    summary.to_csv(RES / "summary.csv")
    pd.set_option("display.width", 220)
    print("\n", summary.round(4).to_string())

    # ---- charts
    fig, ax = plt.subplots(figsize=(11, 6))
    for m in daily_df:
        ax.plot((1 + daily_df[m].fillna(0)).cumprod(), label=m, lw=2.2 if m.startswith("Bench") else 1.4)
    ax.set_yscale("log"); ax.set_title("Out-of-sample growth of $1 (net of 5 bps costs), all 10 test folds")
    ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(RES / "equity_curves.png", dpi=130)

    s = summary.drop(index="Benchmark: equal-weight market (long only)", errors="ignore")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, err, title in [(axes[0], "ic_mean", "ic_std", "Mean daily IC (higher = better ranking)"),
                                (axes[1], "net_sharpe", "net_sharpe_std", "Long-short Sharpe, net of costs")]:
        ax.barh(s.index, s[col], xerr=s[err], color="#2b6cb0", alpha=.85, capsize=3)
        ax.axvline(0, color="k", lw=.8); ax.set_title(title); ax.invert_yaxis(); ax.grid(axis="x", alpha=.3)
    fig.suptitle("Average over 10 walk-forward folds (error bars = std across folds)")
    fig.tight_layout(); fig.savefig(RES / "model_comparison.png", dpi=130)

    if args.leak_demo:
        print("\n=== leakage demo: ordinary shuffled K-fold ===")
        leak = leak_demo(df)
        leak.to_csv(RES / "leak_demo_shuffled_kfold.csv", index=False)
        print(leak.groupby("model").ic_mean.mean())

    json.dump(dict(K=K, embargo_days=EMBARGO_DAYS, quantile=QUANTILE, cost_bps=COST_BPS, features=FEATURES),
              open(MOD / "config.json", "w"), indent=2)
    print("\ndone")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--leak-demo", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test on 40 tickers")
    main(ap.parse_args())
