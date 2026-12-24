# Using Procrustes

This is the order I would use the tools in. The checks only work if you count your trials honestly, so that comes first.

## 1. Count your trials

A trial is every variant you looked at before you picked the one you are about to report: each parameter setting, each rule, each feature set, each period you tried and dropped. If you tried 200 and report one, N is 200.

Put the returns of every trial in one array with a row per period and a column per trial.

```python
import numpy as np
import procrustes as pc

returns = (
    np.random.default_rng(0).standard_normal((1260, 200)) * 0.01
)  # 5 years of daily returns, 200 trials
```

The simulated data here has no edge in any column, so a good check should say so.

## 2. Deflate the Sharpe ratio

```python
result = pc.deflated_sharpe_ratio_from_returns(returns)
result.sharpe, result.expected_max_sharpe, result.dsr
```

`dsr` is the probability that the best column's true Sharpe ratio is above what the best of N skill-less trials would show. The result also holds `n_trials`, `skew`, `kurt` and every other intermediate value. A DSR above 0.95 is the usual bar. On the 118-rule family in the README it was a conservative one: a false positive rate of 0.7% to 1.2%, and low power on five years of data.

If your trials are strongly correlated, pass `adjust_for_correlation=True`. That shrinks N to an effective number of trials. The README's rule family has an average correlation near 0.5, and the adjustment turned 118 rules into about 60.

## 3. Ask how often the winner falls apart

```python
pbo = pc.cscv(returns, n_blocks=16)
pbo.pbo
```

`pbo` is the share of train and test splits in which the column that won in sample landed below the median out of sample. On pure noise it averages 0.5. A single estimate is noisy: with 1,000 strategies and 16 blocks the standard deviation across datasets was 0.10. Read it with that in mind, and see `results/pbo_sampling.csv` for the spread.

## 4. Adjust the t-statistics

```python
t = returns.mean(axis=0) / (returns.std(axis=0, ddof=1) / np.sqrt(len(returns)))
adjusted = pc.adjust_t_statistics(t, method="holm")
adjusted.n_rejected, adjusted.reject
```

`method` can be `"bonferroni"`, `"holm"`, `"bhy"` or `"bh"`. On a lone discovery BHY is harsher than Bonferroni, as the limits section of the README notes.

## 5. Cross-validate without leaking labels

If each label covers a stretch of time, as with "the next 20 days' return", neighbouring labels share data. Give the splitter the start and end of each label and it removes training samples that overlap the test fold, plus an embargo after it.

```python
n = 500
t0 = np.arange(n)  # when each label's window starts
t1 = t0 + 20  # and when it ends
cv = pc.PurgedKFold(5, label_start=t0, label_end=t1, embargo=5)
for train, test in cv.split(np.zeros((n, 1))):
    ...  # fit on train, score on test
```

`CombinatorialPurgedKFold(6, 2, ...)` tests every pair of the six groups and rebuilds five full-length out-of-sample paths from the pieces. Both splitters work with scikit-learn's `cross_val_score` and `GridSearchCV`.

On the market data in this repository, shuffled k-fold leaked badly, and six long contiguous groups removed almost all of that leak on their own. The purge made no measurable difference there. [`experiments.md`](experiments.md) has the table.

## 6. Read the result

- A pass means something. A fail is weak evidence. With five years of daily data a true Sharpe ratio of 1 among 118 related rules usually fails the DSR, and the [power table](experiments.md#how-many-years-the-dsr-needs-added-2026-12-16) shows how many years it takes.
- None of the checks can find trials you forgot to count.
- The rules in the README's experiments are test material. They are not a strategy, and they were charged no costs.

The formulas and where each one comes from are in [`PAPER.md`](../PAPER.md). Every function is listed in [`api.md`](api.md).
