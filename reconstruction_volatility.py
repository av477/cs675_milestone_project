"""Reconstruction error and next week's market volatility.

Question: does the *pattern* of today's stock returns say anything about next week's
volatility beyond what recent volatility already says?

Setup
  Panel     : the 175 stocks with returns on at least 99% of days in 2000-2009. They stay in
              the data afterwards; a stock missing on a day is left out of that day's sums.
  Autoencoder (fit 2000-2009): standardized daily returns of the panel -> 64 -> k -> 64 ->
              back, k = 8 by default. Each stock is standardized with its 2000-2009 mean and
              standard deviation; missing inputs are set to 0 (the stock's mean).
  Score     : reconstruct each later day, convert back to return units, e = r - r_hat, and
              S_t = sum_i e_ti^2 / sum_i r_ti^2 over the same observed stocks. Days with a zero
              denominator are not scored.
  Calibration (2010-2015): the 20th and 80th percentiles of S give two indicators,
              low = S_t below p20 (a move the common factors explain, e.g. a broad sell-off)
              high = S_t above p80 (an unusual cross-section). Both regressions are fit here.
  Market    : m_t = equal-weight average return of all stocks in the data on day t.
  Target    : sample standard deviation of m_{t+1..t+5}, forecast at the close of t.
  Baseline  : OLS of the target on sd5_t and sd20_t (trailing standard deviations of m).
  Augmented : the same plus the low and high indicators.
  Test      : origins from 2016 on, spaced five trading days apart (offset 0), identical for
              both models; the other four offsets are reported too.

Design question: is the score just recent volatility in disguise? The script reports
  - indicator coefficients with Newey-West t-statistics, controlling for sd5 and sd20,
  - the baseline's test residuals by score group (if the baseline already captures
    everything, they should average zero in every group),
  - next-week volatility by score group within terciles of trailing volatility,
  - a stronger baseline that adds today's absolute market return and the cross-sectional
    dispersion of returns, with and without the score,
  - persistence: the gain by calendar year, by volatility regime, without 2020, and with the
    cutoffs and regressions refit every year on an expanding window,
  - robustness to the bottleneck size (k = 4, 16) and to a linear PCA in place of the
    autoencoder.

Outputs: results/reconstruction_volatility/  summary.csv, by_year.csv, by_regime.csv,
         coefficients.csv, robustness.csv, refit_by_year.csv, offsets.csv, groups.csv,
         groups_by_volatility.csv, scores.csv, score_groups.png, FINDINGS.md
Run:     python reconstruction_volatility.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "clean_daily.parquet"
OUT = ROOT / "results" / "reconstruction_volatility"

AE_END = "2009-12-31"          # autoencoder fit block
CAL_END = "2015-12-31"         # calibration block: cutoffs and regressions
H = 5                          # forecast horizon and origin spacing (trading days)
LOW_Q, HIGH_Q = 0.20, 0.80
SEED = 0

GROUP_COLORS = {"low": "#84b9f3", "middle": "#338ced", "high": "#1757ac"}   # ordered: light -> dark
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"


# ------------------------------------------------------------------ data

def load():
    d = pd.read_parquet(DATA, columns=["Date", "Ticker", "ret"])
    wide = d.pivot(index="Date", columns="Ticker", values="ret").sort_index()
    wide = wide.iloc[1:]                                   # first day has no return
    market = wide.mean(axis=1)                             # equal-weight market return
    ae_block = wide.loc[:AE_END]
    panel = ae_block.columns[ae_block.notna().mean() >= 0.99]
    return wide[panel], wide, market


# ------------------------------------------------------------------ reconstruction models

class AE(torch.nn.Module):
    def __init__(self, n, k):
        super().__init__()
        self.enc = torch.nn.Sequential(torch.nn.Linear(n, 64), torch.nn.Tanh(), torch.nn.Linear(64, k))
        self.dec = torch.nn.Sequential(torch.nn.Linear(k, 64), torch.nn.Tanh(), torch.nn.Linear(64, n))

    def forward(self, x):
        return self.dec(self.enc(x))


def fit_autoencoder(z, k, epochs=400, patience=30):
    """Fit on standardized returns z (days x stocks, no NaN); last 20% of days for early stop."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    x = torch.tensor(z, dtype=torch.float32)
    n_val = int(len(x) * 0.2)
    xt, xv = x[:-n_val], x[-n_val:]
    model = AE(x.shape[1], k)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best, best_state, wait = np.inf, None, 0
    g = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(xt), generator=g).split(64):
            opt.zero_grad()
            loss = torch.mean((model(xt[idx]) - xt[idx]) ** 2)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = torch.mean((model(xv) - xv) ** 2).item()
        if v < best - 1e-5:
            best, wait = v, 0
            best_state = {k_: t.clone() for k_, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return lambda a: model(torch.tensor(a, dtype=torch.float32)).detach().numpy()


def fit_pca(z, k):
    _, _, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
    v = vt[:k].T
    mu = z.mean(0)
    return lambda a: (a - mu) @ v @ v.T + mu


def scores(panel, method="ae", k=8):
    """Daily reconstruction score S_t for every day after the autoencoder block."""
    fit = panel.loc[:AE_END]
    mu, sd = fit.mean(), fit.std()
    zfit = ((fit - mu) / sd).fillna(0).values
    recon = fit_autoencoder(zfit, k) if method == "ae" else fit_pca(zfit, k)
    later = panel.loc[panel.index > AE_END]
    obs = later.notna().values
    z = ((later - mu) / sd).fillna(0).values
    r_hat = recon(z) * sd.values + mu.values                 # back to return units
    r = later.fillna(0).values
    e2 = np.where(obs, (r - r_hat) ** 2, 0).sum(1)
    r2 = np.where(obs, r ** 2, 0).sum(1)
    s = np.where(r2 > 0, e2 / np.where(r2 > 0, r2, 1), np.nan)
    return pd.Series(s, index=later.index, name="score")


# ------------------------------------------------------------------ features and target

def frame(market, wide, score):
    df = pd.DataFrame({"m": market})
    df["sd5"] = market.rolling(5).std()
    df["sd20"] = market.rolling(20).std()
    df["abs_m"] = market.abs()
    df["disp"] = wide.std(axis=1)                            # cross-sectional dispersion today
    fwd = pd.concat([market.shift(-j) for j in range(1, H + 1)], axis=1)
    df["target"] = fwd.std(axis=1)
    df.loc[fwd.isna().any(axis=1), "target"] = np.nan
    df["pos"] = np.arange(len(df))
    df = df.join(score, how="inner")
    return df.dropna(subset=["sd5", "sd20", "target", "score"])


def add_groups(df, lo, hi):
    df = df.copy()
    df["low"] = (df.score < lo).astype(float)
    df["high"] = (df.score > hi).astype(float)
    df["group"] = np.select([df.low == 1, df.high == 1], ["low", "high"], "middle")
    return df


BASE = ["sd5", "sd20"]
SCORE = BASE + ["low", "high"]
EXT = BASE + ["abs_m", "disp"]
EXT_SCORE = EXT + ["low", "high"]


# ------------------------------------------------------------------ statistics

def ols(df, cols, lags=H):
    """OLS with Newey-West standard errors. Returns (coef, t) as Series incl. intercept."""
    x = np.column_stack([np.ones(len(df)), df[cols].values])
    y = df.target.values
    xtx_inv = np.linalg.inv(x.T @ x)
    b = xtx_inv @ x.T @ y
    u = y - x @ b
    xu = x * u[:, None]
    s = xu.T @ xu
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        g = xu[L:].T @ xu[:-L]
        s += w * (g + g.T)
    se = np.sqrt(np.diag(xtx_inv @ s @ xtx_inv))
    names = ["const"] + cols
    return pd.Series(b, names), pd.Series(b / se, names)


def predict(b, df, cols):
    return b["const"] + df[cols].values @ b[cols].values


def hac_mean_t(d, lags=4):
    d = np.asarray(d, float)
    n = len(d)
    e = d - d.mean()
    v = e @ e / n
    for L in range(1, lags + 1):
        v += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return d.mean() / np.sqrt(v / n)


def compare(test, b1, c1, b2, c2):
    """MAE of two models on the same origins; gain = MAE1 - MAE2 (positive = model 2 better)."""
    a1 = np.abs(test.target.values - predict(b1, test, c1))
    a2 = np.abs(test.target.values - predict(b2, test, c2))
    d = a1 - a2
    t = hac_mean_t(d) if len(d) > 10 else np.nan
    return {"n": len(d), "mae_1": a1.mean(), "mae_2": a2.mean(), "gain": d.mean(),
            "gain_pct": 100 * d.mean() / a1.mean(), "t_hac": t,
            "p_hac": float(2 * stats.norm.sf(abs(t))) if np.isfinite(t) else np.nan}


# ------------------------------------------------------------------ experiment

def run(df):
    cal = df[df.index <= CAL_END]
    test_all = df[df.index > CAL_END]
    cal = cal[cal.pos < test_all.pos.min() - H]              # no calibration target uses test days
    lo, hi = cal.score.quantile([LOW_Q, HIGH_Q])
    cal, test_all = add_groups(cal, lo, hi), add_groups(test_all, lo, hi)
    fits = {name: ols(cal, cols) for name, cols in
            [("base", BASE), ("score", SCORE), ("ext", EXT), ("ext_score", EXT_SCORE)]}
    test = test_all.iloc[::H]                                # origins five days apart
    return cal, test_all, test, (lo, hi), fits


def offsets(test_all, fits, c1, c2, n1, n2):
    rows = []
    for o in range(H):
        t = test_all.iloc[o::H]
        rows.append({"offset": o, **compare(t, fits[n1][0], c1, fits[n2][0], c2)})
    return pd.DataFrame(rows)


def expanding_refit(df):
    """Each test year: cutoffs and both regressions refit on 2010 .. previous year."""
    rows = []
    years = sorted({d.year for d in df.index if d > pd.Timestamp(CAL_END)})
    for y in years:
        start = pd.Timestamp(f"{y}-01-01")
        tr = df[(df.index > AE_END) & (df.index < start)]
        te = df[(df.index >= start) & (df.index <= f"{y}-12-31")]
        tr = tr[tr.pos < te.pos.min() - H]
        lo, hi = tr.score.quantile([LOW_Q, HIGH_Q])
        tr, te = add_groups(tr, lo, hi), add_groups(te, lo, hi).iloc[::H]
        b1, _ = ols(tr, BASE)
        b2, _ = ols(tr, SCORE)
        rows.append({"year": y, **compare(te, b1, BASE, b2, SCORE)})
    return pd.DataFrame(rows)


def robustness(panel, market, wide):
    rows = []
    for method, k in [("ae", 4), ("ae", 8), ("ae", 16), ("pca", 8)]:
        s = scores(panel, method, k)
        df = frame(market, wide, s)
        cal, test_all, test, _, fits = run(df)
        r = compare(test, fits["base"][0], BASE, fits["score"][0], SCORE)
        off = offsets(test_all, fits, BASE, SCORE, "base", "score")
        rows.append({"reconstruction": "autoencoder" if method == "ae" else "PCA", "k": k,
                     "corr_score_sd5": df.score.corr(df.sd5), **r,
                     "gain_pct_offsets_min": off.gain_pct.min(),
                     "gain_pct_offsets_max": off.gain_pct.max()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ chart

def chart(test, b_base):
    t = test.copy()
    t["resid"] = t.target - predict(b_base, t, BASE)
    order = ["low", "middle", "high"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    panels = [("target", "Next week's market volatility (daily %)", "Following week's volatility"),
              ("resid", "Actual minus baseline forecast (daily %)",
               "Baseline error: what recent volatility misses")]
    for ax, (col, ylab, title) in zip(axes, panels):
        data = [100 * t.loc[t.group == g, col].values for g in order]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops={"color": "#ffffff", "linewidth": 2},
                        whiskerprops={"color": INK_2, "linewidth": 1},
                        capprops={"color": INK_2, "linewidth": 1})
        for patch, g in zip(bp["boxes"], order):
            patch.set_facecolor(GROUP_COLORS[g])
            patch.set_edgecolor(GROUP_COLORS[g])
        for i, d in enumerate(data, start=1):
            ax.scatter([i], [d.mean()], s=36, color=INK, zorder=3, edgecolor="#ffffff", linewidth=1.5)
        ax.set_xticks([1, 2, 3], [f"Low score\n(n={len(data[0])})", f"Middle\n(n={len(data[1])})",
                                  f"High score\n(n={len(data[2])})"])
        if col == "resid":
            ax.axhline(0, color=INK_2, linewidth=1)
        ax.set_ylabel(ylab, color=INK_2)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK_2)
    fig.suptitle("Test origins from 2016, five trading days apart, grouped by the reconstruction "
                 "score's calibration cutoffs (dot = mean; outliers hidden)",
                 fontsize=9.5, color=INK_2, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "score_groups.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ report

def f3(x):
    return f"{x:.3f}"


def write_findings(ctx):
    s, coef, yr, reg, rob, ref, grp, strat, off = (ctx[k] for k in (
        "summary", "coef", "by_year", "by_regime", "robust", "refit", "groups", "strat", "off"))
    main = s.iloc[0]
    gl, gm, gh = (grp.set_index("group").loc[g] for g in ("low", "middle", "high"))
    ext = s.iloc[1]
    pos_years = int((yr.gain > 0).sum())
    pos_ref = int((ref.gain > 0).sum())
    L = ["# Reconstruction error and next week's volatility", "",
         "Generated by `reconstruction_volatility.py`. Autoencoder fit on 2000-2009, score cutoffs "
         f"and regressions fit on 2010-2015, test from 2016 ({main.n} origins five trading days "
         "apart). Volatility is the standard deviation of daily equal-weight market returns, "
         "shown in percent.", "",
         "## Answer in brief", "",
         f"- Adding the two score indicators changes the test mean absolute error from "
         f"{100 * main.mae_1:.4f} to {100 * main.mae_2:.4f} (daily %), a gain of "
         f"{main.gain_pct:+.1f}% (Newey-West t = {main.t_hac:.2f}, p = {main.p_hac:.3f}).",
         f"- Over the five possible origin offsets the gain ranges from {off.gain_pct.min():+.1f}% "
         f"to {off.gain_pct.max():+.1f}%.",
         f"- It is positive in {pos_years} of {len(yr)} test years, and in {pos_ref} of {len(ref)} "
         "years when the cutoffs and regressions are refit every year.",
         f"- Against a stronger baseline that also uses today's absolute market return and the "
         f"cross-sectional dispersion of returns, the score's gain is {ext.gain_pct:+.1f}% "
         f"(t = {ext.t_hac:.2f}).",
         f"- The score mostly mirrors volatility (correlation with sd5: {ctx['corr']:.2f}). "
         f"Low-score days, when the common factors explain the day well (broad moves), are "
         f"followed by higher volatility ({100 * gl.target:.2f}% vs {100 * gm.target:.2f}% for "
         f"middle days), but they are already volatile today (sd5 {100 * gl.sd5:.2f}% vs "
         f"{100 * gm.sd5:.2f}%). Given sd5 and sd20, the baseline's errors average "
         f"{100 * gl.resid:+.3f}% on low-score days and {100 * gh.resid:+.3f}% on high-score "
         f"days: little is left for the score to add.", "",
         "## Score groups", "",
         f"Calibration cutoffs: 20th percentile {ctx['lo']:.3f}, 80th percentile {ctx['hi']:.3f}. "
         f"Correlation of the score with sd5 on all scored days: {ctx['corr']:.2f}.", "",
         "| Group (test origins) | Origins | Mean sd5 today | Mean next-week vol | Mean baseline error |",
         "|---|---|---|---|---|"]
    for _, r in grp.iterrows():
        L.append(f"| {r.group} | {r.n} | {100 * r.sd5:.3f}% | {100 * r.target:.3f}% | "
                 f"{100 * r.resid:+.3f}% |")
    L += ["", "![Score groups](score_groups.png)", "",
          "## Calibration regressions (2010-2015, Newey-West t in parentheses)", "",
          "| Term | Baseline | With score | Stronger baseline | Stronger + score |",
          "|---|---|---|---|---|"]
    for term in coef.index:
        cells = []
        for m in ("base", "score", "ext", "ext_score"):
            b, t = coef.loc[term, f"{m}_coef"], coef.loc[term, f"{m}_t"]
            cells.append("" if pd.isna(b) else f"{b:.4f} ({t:.1f})")
        L.append(f"| {term} | " + " | ".join(cells) + " |")
    L += ["", "## Test comparison", "",
          "| Comparison | Origins | MAE without score | MAE with score | Gain | t (HAC) | p |",
          "|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        L.append(f"| {r.comparison} | {r.n} | {100 * r.mae_1:.4f}% | {100 * r.mae_2:.4f}% | "
                 f"{r.gain_pct:+.1f}% | {r.t_hac:.2f} | {r.p_hac:.3f} |")
    L += ["", "Gain by origin offset (baseline vs with score):", "",
          "| Offset | Origins | Gain | t (HAC) |", "|---|---|---|---|"]
    for _, r in off.iterrows():
        L.append(f"| {int(r.offset)} | {r.n} | {r.gain_pct:+.1f}% | {r.t_hac:.2f} |")
    L += ["", "## Is it just recent volatility?", "",
          "Next-week volatility by score group within terciles of today's sd20 "
          "(terciles from the calibration block):", "",
          "| sd20 tercile | Low score | Middle | High score |", "|---|---|---|---|"]
    for t_, r in strat.iterrows():
        cells = [("" if pd.isna(r[g]) else f"{100 * r[g]:.3f}% (n={int(r[g + '_n'])})")
                 for g in ("low", "middle", "high")]
        L.append(f"| {t_} | " + " | ".join(cells) + " |")
    L += ["", "## Does the gain persist?", "",
          "| Year | Origins | Gain (fixed 2010-15 fit) | Gain (refit each year) |",
          "|---|---|---|---|"]
    rf = ref.set_index("year")
    for _, r in yr.iterrows():
        g2 = rf.gain_pct.get(r.year, np.nan)
        L.append(f"| {r.year} | {r.n} | {r.gain_pct:+.1f}% | {g2:+.1f}% |")
    L += ["", "| Volatility regime at the origin (sd20 tercile) | Origins | Gain | t (HAC) |",
          "|---|---|---|---|"]
    for _, r in reg.iterrows():
        L.append(f"| {r.regime} | {r.n} | {r.gain_pct:+.1f}% | {r.t_hac:.2f} |")
    L += ["", "## Robustness: bottleneck size and a linear PCA", "",
          "| Reconstruction | k | Corr(score, sd5) | Gain | t (HAC) | Range over offsets |",
          "|---|---|---|---|---|---|"]
    for _, r in rob.iterrows():
        L.append(f"| {r.reconstruction} | {r.k} | {r.corr_score_sd5:.2f} | {r.gain_pct:+.1f}% | "
                 f"{r.t_hac:.2f} | {r.gain_pct_offsets_min:+.1f}% to {r.gain_pct_offsets_max:+.1f}% |")
    L += ["", "## How to read the design question", "",
          "High-score days could simply be volatile days, in which case the indicators would only "
          "repeat sd5 and sd20. The evidence that the score adds information has to be conditional "
          "on recent volatility:", "",
          "1. **Coefficients given sd5 and sd20.** The indicator coefficients in the calibration "
          "regression measure the shift in next-week volatility at the same recent volatility.",
          "2. **Baseline errors by group.** If the baseline already used everything the score "
          "knows, its test errors would average zero in each score group. A group with a "
          "systematic error is information the baseline misses.",
          "3. **Within volatility terciles.** Comparing score groups at similar sd20 removes most "
          "of the shared volatility.",
          "4. **A stronger baseline.** Today's absolute market move and cross-sectional "
          "dispersion are cheap alternatives that also capture an unusual day; the score has to "
          "add something beyond them too.",
          "5. **Out of sample, on identical origins.** Both models are scored on the same "
          "non-overlapping test origins, with Newey-West errors because volatility is "
          "persistent from week to week.", "",
          "Persistence is checked by calendar year, by volatility regime, without 2020, with a "
          "yearly refit on an expanding window, over all five origin offsets, and with other "
          "reconstruction models. A real effect should keep its sign in most years and regimes "
          "rather than come from one crisis.", ""]
    (OUT / "FINDINGS.md").write_text("\n".join(L), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel, wide, market = load()
    print(f"panel: {panel.shape[1]} stocks; days {len(panel)}")
    score = scores(panel, "ae", 8)
    df = frame(market, wide, score)
    cal, test_all, test, (lo, hi), fits = run(df)
    print(f"calibration days {len(cal)}, test origins {len(test)}; cutoffs {lo:.3f} {hi:.3f}")

    summary = pd.DataFrame([
        {"comparison": "Baseline (sd5, sd20) vs + score indicators",
         **compare(test, fits["base"][0], BASE, fits["score"][0], SCORE)},
        {"comparison": "Stronger baseline (+ |m_t|, dispersion) vs + score indicators",
         **compare(test, fits["ext"][0], EXT, fits["ext_score"][0], EXT_SCORE)},
        {"comparison": "Baseline vs + score, excluding 2020",
         **compare(test[test.index.year != 2020], fits["base"][0], BASE, fits["score"][0], SCORE)},
    ])
    coef = pd.concat({f"{m}_{kind}": fits[m][i] for m in fits for i, kind in ((0, "coef"), (1, "t"))},
                     axis=1).reindex(["const"] + EXT_SCORE)
    yr = pd.DataFrame([{"year": y, **compare(g, fits["base"][0], BASE, fits["score"][0], SCORE)}
                       for y, g in test.groupby(test.index.year)])
    t1, t2 = cal.sd20.quantile([1 / 3, 2 / 3])
    regime = pd.cut(test.sd20, [-np.inf, t1, t2, np.inf], labels=["calm", "normal", "turbulent"])
    reg = pd.DataFrame([{"regime": r, **compare(test[regime == r], fits["base"][0], BASE,
                                                fits["score"][0], SCORE)}
                        for r in ["calm", "normal", "turbulent"]])
    off = offsets(test_all, fits, BASE, SCORE, "base", "score")
    ref = expanding_refit(df)

    t = test.copy()
    t["resid"] = t.target - predict(fits["base"][0], t, BASE)
    groups = t.groupby("group").agg(n=("target", "size"), sd5=("sd5", "mean"),
                                    target=("target", "mean"), resid=("resid", "mean"))
    groups = groups.reindex(["low", "middle", "high"]).reset_index()
    t["tercile"] = pd.cut(t.sd20, [-np.inf, t1, t2, np.inf], labels=["calm", "normal", "turbulent"])
    strat = t.pivot_table(index="tercile", columns="group", values="target", aggfunc="mean",
                          observed=False)
    cnt = t.pivot_table(index="tercile", columns="group", values="target", aggfunc="size",
                        observed=False)
    for g in ("low", "middle", "high"):
        strat[g + "_n"] = cnt.get(g, 0)

    rob = robustness(panel, market, wide)
    chart(test, fits["base"][0])

    summary.to_csv(OUT / "summary.csv", index=False)
    coef.to_csv(OUT / "coefficients.csv")
    yr.to_csv(OUT / "by_year.csv", index=False)
    reg.to_csv(OUT / "by_regime.csv", index=False)
    rob.to_csv(OUT / "robustness.csv", index=False)
    ref.to_csv(OUT / "refit_by_year.csv", index=False)
    off.to_csv(OUT / "offsets.csv", index=False)
    groups.to_csv(OUT / "groups.csv", index=False)
    strat.to_csv(OUT / "groups_by_volatility.csv")
    df[["score", "sd5", "sd20", "target"]].to_csv(OUT / "scores.csv")
    write_findings({"summary": summary, "coef": coef, "by_year": yr, "by_regime": reg,
                    "robust": rob, "refit": ref, "groups": groups, "strat": strat, "off": off,
                    "lo": lo, "hi": hi, "corr": df.score.corr(df.sd5)})

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.round(4).to_string())
        print(coef.round(4).to_string())
        print(groups.round(5).to_string())
        print(yr[["year", "n", "gain_pct", "t_hac"]].round(2).to_string())
        print(ref[["year", "n", "gain_pct"]].round(2).to_string())
        print(reg.round(3).to_string())
        print(off[["offset", "n", "gain_pct", "t_hac"]].round(2).to_string())
        print(rob.round(3).to_string())
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
