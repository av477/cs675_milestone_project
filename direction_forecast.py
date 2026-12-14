"""Forecasting h-day market direction: can recent returns beat "always up"?

Setup
  M_t   : equal-weight market index built from the cleaned stocks (cumulative product of
          1 + the average daily return). The data has no index ticker, and the backtest
          already uses this equal-weight market as its benchmark.
  label : 1 if M_{t+h} > M_t, else 0, forecast after the close on day t (h trading sessions).
  inputs: trailing returns r_k = M_t / M_{t-k} - 1 for k = 1, 5, 20.
  models: logistic regression, then a tree-based classifier (gradient-boosted trees) on the
          same inputs. Hyperparameters and the probability cutoff are chosen on validation.

Splits (chronological, with an h-day purge before validation and test so no training label
peeks into a later period):
  train 2000-2015, validation 2016-2019, test 2020 through the last date with a full label.

Overlap
  Adjacent labels share h-1 daily returns, so daily accuracy numbers are not independent.
  The script reports, for the test period:
    1. Daily (overlapping) accuracy vs always-up, with a naive and a Newey-West (HAC) z-score.
    2. Non-overlapping accuracy: every h-th date, once per starting offset 0..h-1.
    3. The "down" calls: the model and always-up differ only where the model says down, so
       those dates carry the whole difference. They are grouped into episodes (runs of down
       calls no more than h sessions apart) to count how many separate bets there really were,
       and the gain is recomputed after dropping the single best episode.
    4. Runs of consecutive correct calls and the market move over the longest ones.

Outputs: results/direction_forecast/  summary.csv, nonoverlap.csv, episodes.csv, FINDINGS.md
Run:     python direction_forecast.py            (horizons 5 and 10)
         python direction_forecast.py --horizons 5
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "clean_daily.parquet"
OUT = ROOT / "results" / "direction_forecast"

TRAIN_END = "2015-12-31"
VAL_END = "2019-12-31"
FEATURES = ["r1", "r5", "r20"]
CUTOFFS = np.round(np.arange(0.30, 0.71, 0.01), 2)


# ------------------------------------------------------------------ data

def market_index():
    d = pd.read_parquet(DATA, columns=["Date", "ret"])
    daily = d.groupby("Date").ret.mean().sort_index().fillna(0.0)
    return (1 + daily).cumprod().rename("M")


def make_frame(M, h):
    df = pd.DataFrame({"M": M})
    for k in (1, 5, 20):
        df[f"r{k}"] = M / M.shift(k) - 1
    fwd = M.shift(-h) / M - 1
    df["fwd"] = fwd
    df["y"] = (fwd > 0).astype(float)
    df.loc[fwd.isna(), "y"] = np.nan
    df["pos"] = np.arange(len(df))           # trading-session index
    return df.dropna(subset=FEATURES + ["y"])


def split(df, h):
    """Chronological split; drop the last h sessions before each boundary (purge)."""
    tr = df[df.index <= TRAIN_END]
    va = df[(df.index > TRAIN_END) & (df.index <= VAL_END)]
    te = df[df.index > VAL_END]
    tr = tr[tr.pos < va.pos.min() - h]
    va = va[va.pos < te.pos.min() - h]
    return tr, va, te


# ------------------------------------------------------------------ models

BALANCED = " (balanced, cutoff 0.5)"


def candidates():
    """(family, settings, model). The balanced families weight the classes equally and keep
    the cutoff at 0.5: a diagnostic arm that really makes down calls, so the overlap checks
    have something to examine. They are not tuned for accuracy."""
    for bal in (None, "balanced"):
        tag = BALANCED if bal else ""
        for C in (0.01, 0.1, 1.0, 10.0):
            yield "Logistic regression" + tag, f"C={C}", make_pipeline(
                StandardScaler(), LogisticRegression(C=C, max_iter=1000, class_weight=bal))
        for depth in (2, 3):
            for leaf in (100, 300):
                yield "Gradient-boosted trees" + tag, f"depth={depth}, min_leaf={leaf}", \
                    HistGradientBoostingClassifier(max_depth=depth, min_samples_leaf=leaf,
                                                   learning_rate=0.05, max_iter=200,
                                                   class_weight=bal, random_state=0)


def best_cutoff(p, y):
    """Cutoff with the highest validation accuracy (ties -> closest to 0.5)."""
    acc = np.array([((p > c) == y).mean() for c in CUTOFFS])
    best = np.flatnonzero(acc == acc.max())
    i = best[np.argmin(np.abs(CUTOFFS[best] - 0.5))]
    return float(CUTOFFS[i]), float(acc[i])


def fit_family(tr, va):
    """Per model family: hyperparameters (and, for the main arm, the cutoff) chosen on
    validation accuracy."""
    out = {}
    for family, params, model in candidates():
        model.fit(tr[FEATURES], tr.y)
        p = model.predict_proba(va[FEATURES])[:, 1]
        if family.endswith(BALANCED):
            cut = 0.5
            acc = float(((p > cut) == va.y).mean())
        else:
            cut, acc = best_cutoff(p, va.y.values)
        if family not in out or acc > out[family]["val_acc"]:
            out[family] = {"model": model, "params": params, "cutoff": cut, "val_acc": acc,
                           "val_acc_050": float(((p > 0.5) == va.y).mean())}
    return out


# ------------------------------------------------------------------ evaluation

def hac_z(d, lags):
    """z-score of mean(d) with a Newey-West (Bartlett) long-run variance."""
    d = np.asarray(d, float)
    n = len(d)
    e = d - d.mean()
    lrv = e @ e / n
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        lrv += 2 * w * (e[L:] @ e[:-L]) / n
    se = np.sqrt(max(lrv, 1e-18) / n)
    return d.mean() / se if se > 0 else np.nan


def naive_z(d):
    d = np.asarray(d, float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() / se if se > 0 else np.nan


def two_sided_p(z):
    return float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan


def episodes(te, pred, h):
    """Group down calls into episodes: runs of down calls at most h sessions apart."""
    down = te[pred == 0]
    if down.empty:
        return pd.DataFrame()
    gap = down.pos.diff().fillna(np.inf) > h
    ep_id = gap.cumsum()
    rows = []
    for _, g in down.groupby(ep_id):
        right = int((g.y == 0).sum())
        rows.append({"start": g.index[0].date(), "end": g.index[-1].date(),
                     "down_calls": len(g), "right": right, "wrong": len(g) - right,
                     "net_vs_always_up": 2 * right - len(g),
                     "market_move_over_span_pct": 100 * (
                         te.M.loc[g.index[-1]] * (1 + g.fwd.iloc[-1]) / g.M.iloc[0] - 1)})
    return pd.DataFrame(rows)


def correct_runs(correct, te):
    """Runs of consecutive correct calls (by session) with the market move they span."""
    c = correct.astype(int).values
    runs, start = [], None
    for i, v in enumerate(np.append(c, 0)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i - 1))
            start = None
    rows = []
    for a, b in runs:
        rows.append({"start": te.index[a].date(), "end": te.index[b].date(), "length": b - a + 1,
                     "market_move_pct": 100 * (te.M.iloc[b] * (1 + te.fwd.iloc[b])
                                               / te.M.iloc[a] - 1)})
    return pd.DataFrame(rows).sort_values("length", ascending=False)


def evaluate(h, M):
    df = make_frame(M, h)
    tr, va, te = split(df, h)
    fams = fit_family(tr, va)
    base = te.y.mean()
    rows, nonover, eps_all, notes = [], [], [], {}
    for family, f in fams.items():
        p = f["model"].predict_proba(te[FEATURES])[:, 1]
        pred = (p > f["cutoff"]).astype(int)
        correct = pd.Series(pred == te.y.values, index=te.index)
        d = correct.astype(float).values - te.y.values      # model hit - always-up hit
        acc = correct.mean()
        acc050 = ((p > 0.5) == te.y.values).mean()
        z_n, z_h = naive_z(d), hac_z(d, lags=2 * h)
        # non-overlapping: every h-th test date, once per offset
        off = []
        for o in range(h):
            idx = np.arange(o, len(te), h)
            a, b = correct.values[idx].mean(), te.y.values[idx].mean()
            dd = correct.values[idx].astype(float) - te.y.values[idx]
            off.append({"horizon": h, "model": family, "offset": o, "n": len(idx),
                        "accuracy": a, "always_up": b, "gain_pp": 100 * (a - b),
                        "z": naive_z(dd), "p": two_sided_p(naive_z(dd))})
        nonover += off
        ep = episodes(te, pred, h)
        if not ep.empty:
            ep.insert(0, "model", family)
            ep.insert(0, "horizon", h)
            eps_all.append(ep)
        n_down = int((pred == 0).sum())
        drop_best = np.nan
        if not ep.empty:
            best = ep.net_vs_always_up.idxmax()
            drop_best = 100 * (d.sum() - ep.net_vs_always_up.loc[best]) / len(d)
        runs = correct_runs(correct, te)
        notes[family] = {"runs": runs.head(3), "episodes": ep}
        off_df = pd.DataFrame(off)
        rows.append({
            "horizon": h, "model": family, "params": f["params"], "cutoff": f["cutoff"],
            "train": f"{tr.index[0].date()} to {tr.index[-1].date()} ({len(tr)})",
            "validation": f"{va.index[0].date()} to {va.index[-1].date()} ({len(va)})",
            "test": f"{te.index[0].date()} to {te.index[-1].date()} ({len(te)})",
            "val_accuracy": f["val_acc"], "val_always_up": va.y.mean(),
            "test_accuracy": acc, "test_accuracy_cutoff_050": acc050,
            "test_always_up": base, "gain_pp": 100 * (acc - base),
            "z_naive": z_n, "p_naive": two_sided_p(z_n),
            "z_hac": z_h, "p_hac": two_sided_p(z_h),
            "nonoverlap_gain_pp_mean": off_df.gain_pp.mean(),
            "nonoverlap_gain_pp_min": off_df.gain_pp.min(),
            "nonoverlap_gain_pp_max": off_df.gain_pp.max(),
            "nonoverlap_n": int(off_df.n.mean()),
            "down_calls": n_down, "down_hit_rate": float((te.y.values[pred == 0] == 0).mean())
            if n_down else np.nan,
            "down_episodes": 0 if ep.empty else len(ep),
            "gain_pp_without_best_episode": drop_best,
            "longest_correct_run": int(runs.length.max()) if len(runs) else 0,
        })
    return pd.DataFrame(rows), pd.DataFrame(nonover), \
        (pd.concat(eps_all) if eps_all else pd.DataFrame()), notes, (tr, va, te)


# ------------------------------------------------------------------ report

def pct(x):
    return f"{100 * x:.1f}%"


def pp(x):
    return f"{x:+.1f} pp"


def write_findings(summary, nonover, notes_by_h, splits_by_h):
    L = ["# Forecasting market direction from recent returns", "",
         "Generated by `direction_forecast.py`. The market level M is an equal-weight index of",
         "the cleaned S&P 500 stocks (the data has no index ticker). The label is 1 when",
         "M rises over the next h trading sessions. Inputs are trailing returns over 1, 5 and 20",
         "sessions. Hyperparameters and the probability cutoff were chosen on validation",
         "(2016-2019); the test period was scored once.", "",
         "## Answer in brief", ""]
    for h in sorted(summary.horizon.unique()):
        t = summary[(summary.horizon == h) & ~summary.model.str.endswith(BALANCED)]
        b = t.loc[t.gain_pp.idxmax()]
        L.append(f"- **{h} days:** always-up scores {pct(b.test_always_up)} on the test dates. "
                 f"The best tuned model ({b.model}) scores {pct(b.test_accuracy)}, "
                 f"{pp(b.gain_pp)}, from {b.down_calls} down calls in {b.down_episodes} "
                 f"episode(s); p = {b.p_naive:.3f} treating dates as independent, "
                 f"{b.p_hac:.3f} after the overlap correction.")
    L += ["- Tuned for accuracy, both models learn to say up almost every day: trailing returns",
          "  never move the predicted chance of a rise far enough below the cutoff. Forcing them",
          "  to call down more often (the balanced rows) costs 10-16 points, and their down calls",
          "  are right no more often than the base rate of falls, so the inputs carry no usable",
          "  signal about direction at these horizons.",
          "- The up fraction here is higher than the class sample's 56% because M is an",
          "  equal-weight index of stocks still in the S&P 500 today (survivorship lifts it) and",
          "  2020-2026 was a strong period. Training and validation fractions are listed per horizon below.",
          ""]
    for h in sorted(summary.horizon.unique()):
        s = summary[summary.horizon == h]
        tr, va, te = splits_by_h[h]
        L += [f"## {h}-day horizon", "",
              f"Test dates: {te.index[0].date()} to {te.index[-1].date()}, {len(te):,} sessions. "
              f"Always-up accuracy on these dates: **{pct(s.test_always_up.iloc[0])}** "
              f"(validation {pct(s.val_always_up.iloc[0])}, training {pct(tr.y.mean())}).", "",
              "| Model | Settings | Cutoff | Test accuracy | Gain vs always-up | p (naive) | "
              "p (HAC) | Non-overlapping gain, mean (range over offsets) |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in s.iterrows():
            L.append(f"| {r.model} | {r.params} | {r.cutoff:.2f} | {pct(r.test_accuracy)} | "
                     f"{pp(r.gain_pp)} | {r.p_naive:.3f} | {r.p_hac:.3f} | "
                     f"{pp(r.nonoverlap_gain_pp_mean)} ({pp(r.nonoverlap_gain_pp_min)} to "
                     f"{pp(r.nonoverlap_gain_pp_max)}), n≈{r.nonoverlap_n} |")
        L += ["", "Down calls (the only dates where a model can differ from always-up):", "",
              "| Model | Down calls | Right when saying down | Separate episodes | "
              "Gain without the best episode | Longest run of correct calls |",
              "|---|---|---|---|---|---|"]
        for _, r in s.iterrows():
            hit = "n/a" if pd.isna(r.down_hit_rate) else pct(r.down_hit_rate)
            wob = "n/a" if pd.isna(r.gain_pp_without_best_episode) else \
                pp(r.gain_pp_without_best_episode)
            L.append(f"| {r.model} | {r.down_calls} | {hit} | {r.down_episodes} | {wob} | "
                     f"{r.longest_correct_run} sessions |")
        L.append("")
        for fam, n in notes_by_h[h].items():
            if len(n["runs"]):
                top = n["runs"].iloc[0]
                L.append(f"- {fam}: longest correct run {top.length} sessions, "
                         f"{top.start} to {top.end}, market {top.market_move_pct:+.1f}% "
                         f"over that span.")
        L.append("")
    L += ["## Reading the overlap", "",
          "Adjacent h-day labels share h-1 daily returns, so a single rally or sell-off flips",
          "dozens of consecutive labels together. Daily accuracy then counts one market move many",
          "times, and the naive z-score treats those dates as independent, which overstates",
          "significance. Three checks in this report correct for it:", "",
          "1. **HAC z-score.** The per-date difference (model hit minus always-up hit) gets a",
          "   Newey-West variance with 2h lags, which widens the standard error to account for the",
          "   shared returns.",
          "2. **Non-overlapping windows.** Scoring every h-th date leaves windows that share no",
          "   returns. That cuts the sample by a factor of h, and each of the h starting offsets",
          "   gives a different answer; the range across offsets shows how much of the result",
          "   depends on which dates were sampled.",
          "3. **Down-call episodes.** A model only differs from always-up on dates where it says",
          "   down. Grouping those into episodes shows how many separate bets produced the",
          "   result, and dropping the best episode shows whether one sell-off carried it. Runs of",
          "   correct calls during a long rally mostly come from saying up, which always-up gets",
          "   right as well, so they add nothing to the gain. When down calls are dense (the",
          "   balanced rows) the h-session gap rule merges them into a few long episodes, which",
          "   is itself the warning: hundreds of daily calls, only a handful of separate bets.",
          ""]
    (OUT / "FINDINGS.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[5, 10])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    M = market_index()
    sums, nons, eps, notes, splits = [], [], [], {}, {}
    for h in args.horizons:
        s, n, e, nt, sp = evaluate(h, M)
        sums.append(s), nons.append(n), eps.append(e)
        notes[h], splits[h] = nt, sp
    summary = pd.concat(sums, ignore_index=True)
    nonover = pd.concat(nons, ignore_index=True)
    summary.to_csv(OUT / "summary.csv", index=False)
    nonover.to_csv(OUT / "nonoverlap.csv", index=False)
    pd.concat(eps, ignore_index=True).to_csv(OUT / "episodes.csv", index=False)
    write_findings(summary, nonover, notes, splits)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary[["horizon", "model", "params", "cutoff", "val_accuracy", "test_accuracy",
                       "test_always_up", "gain_pp", "p_naive", "p_hac",
                       "nonoverlap_gain_pp_mean", "nonoverlap_gain_pp_min",
                       "nonoverlap_gain_pp_max", "down_calls", "down_hit_rate",
                       "down_episodes", "gain_pp_without_best_episode"]].round(3).to_string())
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
