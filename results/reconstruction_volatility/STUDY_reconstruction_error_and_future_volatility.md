# Study: Reconstruction Error and Future Volatility (plain-language guide)

This guide explains the experiment in everyday language, for readers without a
statistics or machine-learning background. The code is
[`reconstruction_volatility.py`](../../reconstruction_volatility.py). The full
numeric results are in [FINDINGS.md](FINDINGS.md).

## The question

**Can the pattern of how stocks moved today warn us that next week will be
bumpy, beyond what we already know from how bumpy the last few weeks were?**

## Words you need first

- **Return:** how much a stock's price changed in a day, as a percentage.
  A stock that goes from $100 to $102 has a +2% return.
- **Volatility:** how much returns jump around. A calm week has returns like
  +0.1%, −0.2%, +0.1%. A stormy week has +3%, −4%, +2%. It is measured with the
  **standard deviation**, which is roughly the typical size of a move away from
  the average.
- **The market:** one number per day, the average return of all the stocks.

## Step 1: teach a machine what a "normal day" looks like

An **autoencoder** is a model that learns to squeeze something and rebuild it.
Here, it takes the returns of all ~175 stocks on one day and squeezes them into
a few numbers (we used 8). Then it tries to rebuild all 175 returns from just
those few numbers.

This works because stocks don't move independently. Banks tend to move
together, tech stocks move together, and everything moves with the overall
market. The autoencoder learns these common patterns from an early block of
years; we used 2000–2009.

An analogy: it's like describing a crowd's movement with a few words ("everyone
drifted left, the people at the back ran"). If the crowd did something ordinary,
that short description lets you redraw it well. If people scattered in odd,
unrelated directions, the short description misses a lot.

## Step 2: give every later day a "strangeness score"

For each day after the training years:

1. Feed in the real returns and let the autoencoder rebuild them.
2. **Error** (e) = real return − rebuilt return, for each stock.
3. **Score** S = (sum of squared errors) ÷ (sum of squared returns).

The score is the share of that day's movement the model **couldn't** explain.

- S near 0: the day followed familiar patterns.
- S near 1: the common patterns explain almost nothing; stocks did their own
  unusual things.

Two details:

- **Divide by the returns:** this makes a wild day and a quiet day comparable.
  You're measuring the *share* unexplained, not its raw size.
- **Skip days where the bottom is zero:** if every return is zero, there's
  nothing to divide by.

**"Consider both tails":** you might expect high scores (weird days) to signal
trouble. But in a **crash, almost every stock falls together**. That's very easy
to rebuild ("everything went down"), so a crash gets a *low* score. Both extremes
might carry warnings, so you watch both.

## Step 3: decide what counts as "low" and "high"

Use a later stretch of years as a **calibration block** (we used 2010–2015):

- Find the 20th percentile of the scores there. Days below it are flagged **low**.
- Find the 80th percentile. Days above it are flagged **high**.
- Everything in between is **middle**.

Then **freeze those cutoffs** and use the same numbers on future days. You must
never set cutoffs using the future, or the test is cheating.

## Step 4: say what we're predicting

Standing at today's close (day t), predict the **volatility of the market over
the next 5 trading days** (t+1 through t+5): the standard deviation of those five
daily market returns.

## Step 5: compare two forecasting models

**Model A (baseline):** a simple straight-line formula (linear regression) using
only:

- volatility over the past 5 days
- volatility over the past 20 days

This is the "we already know recent volatility" model. Volatility tends to
persist, so a rough recent stretch usually means a rough next week. It's a hard
baseline to beat.

**Model B:** the same formula plus two yes/no flags: "was today a low-score
day?" and "was today a high-score day?"

Both models are fitted on the calibration years.

## Step 6: run a fair test

- Use later, unseen years (we used 2016 onward).
- Pick test days **5 trading days apart**, so each predicted week is separate and
  no week is counted twice.
- Use the **exact same test days** for both models.
- Compare **mean absolute error (MAE)**: the average size of the miss, ignoring
  direction. Lower is better.

If Model B's MAE is clearly lower, the score adds something.

**The chart** ([score_groups.png](score_groups.png)) groups the test days into
low, middle and high score, and shows how volatile the following week actually
was for each group. This shows whether the groups really lead to different weeks.

## The design question, the tricky part

> "If high-error days are already volatile, what evidence shows the score adds
> information?"

The worry is a **disguise**. Suppose low-score days are mostly crash days. Crash
days are already volatile, and Model A already knows recent volatility is high,
so it already predicts a rough week. The score would look like a warning sign,
but it would only repeat what recent volatility already says.

Real evidence that the score adds something would be:

- **Model A's leftover errors differ by group.** Take Model A's misses and group
  them by score. If Model A keeps under-predicting after low-score days, the score
  knows something Model A doesn't. If the misses average zero in every group, it
  adds nothing.
- **The flags matter in Model B.** Their coefficients should be clearly non-zero
  even with recent volatility included.
- **Like-for-like comparison:** take days with *similar* recent volatility and
  check whether the score still separates calm weeks from rough ones.

> "Does any gain persist across different market periods?"

One lucky stretch, such as COVID in 2020, could produce a fake win. So check:

- Year by year: does Model B win most years, or just one?
- With 2020 removed.
- In calm, normal and turbulent periods separately.
- With a different starting day for the 5-day spacing.
- Refitting the model each year, as you would in real life.

A genuine signal should hold up in most of these. A fluke shows up in only one.

## What we found

The score mostly **mirrors volatility**: low-score days are already volatile
days (correlation of the score with past-5-day volatility: −0.41). Once recent
volatility is known, the score adds nothing:

| Check | Result |
|---|---|
| MAE, Model A → Model B (535 test weeks) | 0.3470% → 0.3481% (−0.3%, p = 0.19, not significant) |
| Model A's leftover error by group | about zero in low, middle and high groups |
| Flag coefficients in Model B | t = 0.2 (low) and −1.8 (high), not significant |
| Years where Model B wins | 4 of 11 (3 of 11 when refit yearly) |
| Calm / normal / turbulent periods | worse in all three |
| Excluding 2020 | −0.3% |
| Other autoencoder sizes and PCA | same answer |

**Bottom line:** the reconstruction score looks informative on its own only
because it reflects how volatile the market already is. It does not improve
next-week volatility forecasts beyond the trailing 5-day and 20-day volatility.
