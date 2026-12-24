# API reference

Sharpe ratios are per observation unless stated. Kurtosis is the raw fourth moment, 3 for a Normal distribution.

```python
import numpy as np
import procrustes as pc

returns = np.random.default_rng(0).standard_normal((1260, 200)) * 0.01  # T x N trials

pc.deflated_sharpe_ratio_from_returns(returns).dsr  # best column, deflated for 200 trials
pc.cscv(returns, n_blocks=16).pbo  # probability of backtest overfitting
```

## Sharpe ratio inference (`procrustes.sharpe`)

| Function | Returns |
|---|---|
| `sharpe_ratio(returns, axis=0, ddof=1)` | Mean over standard deviation, one value per column |
| `return_moments(returns)` | `(sharpe, skew, kurt, n_obs)` of one series |
| `sharpe_ratio_std(sr, n_obs, skew=0, kurt=3)` | Standard error of an estimated Sharpe ratio |
| `probabilistic_sharpe_ratio(sr, n_obs, sr_benchmark=0, skew=0, kurt=3)` | Probability that the true Sharpe ratio is above the benchmark |
| `min_track_record_length(sr, sr_benchmark=0, skew=0, kurt=3, confidence=0.95)` | Observations needed for the PSR to reach `confidence` |
| `expected_max_standard_normal(n_trials)` | Expected maximum of N standard Normal draws. Below N = 2 it uses a linear interpolation of my own that is not in the paper (`PAPER.md` section 3) |
| `expected_max_sharpe(n_trials, sr_variance, sr_mean=0)` | Expected best Sharpe ratio among N trials |
| `average_correlation(corr)` | Mean off-diagonal entry of a correlation matrix |
| `effective_number_of_trials(n_trials, avg_correlation)` | `ρ + (1 - ρ)·N` |
| `deflated_sharpe_ratio(sr, n_obs, n_trials, sr_variance, skew=0, kurt=3, avg_correlation=None)` | PSR against the expected best of N skill-less trials |
| `deflated_sharpe_ratio_from_returns(returns, selected=None, adjust_for_correlation=False)` | `DeflatedSharpeResult` for one column of a `T × N` matrix, with every intermediate value |
| `min_backtest_length(n_trials, target_sharpe=1.0)` | Years below which the best of N skill-less trials is expected to reach an annualised `target_sharpe` |
| `min_backtest_length_upper_bound(n_trials, target_sharpe=1.0)` | `2·ln(N) / target²` |

## Probability of backtest overfitting (`procrustes.pbo`)

| Function | Returns |
|---|---|
| `cscv(returns, n_blocks=16, metric=None)` | `PBOResult` with `pbo`, `logits`, `selected`, `is_performance`, `oos_performance`, `degradation_slope`, `degradation_intercept`, `prob_oos_loss` |
| `n_cscv_combinations(n_blocks)` | Number of splits, `C(S, S/2)` |

`metric` is any function from a `rows × N` array to N scores. The default is the Sharpe ratio.

## Cross-validation (`procrustes.cv`)

| Class or function | Purpose |
|---|---|
| `PurgedKFold(n_splits=5, label_start=None, label_end=None, embargo=0)` | K contiguous folds. Training samples whose label interval overlaps the test fold are dropped, and so are the `embargo` samples after it |
| `CombinatorialPurgedKFold(n_groups=6, n_test_groups=2, label_start=None, label_end=None, embargo=0)` | Every combination of k out of N groups as a test set |
| `.split(X, y=None, groups=None)` | Yields `(train, test)` index arrays |
| `.get_n_splits()` | Number of splits |
| `CombinatorialPurgedKFold.n_paths` | `(k/N)·C(N, k)` |
| `CombinatorialPurgedKFold.path_splits()` | Which split feeds each group of each path |
| `CombinatorialPurgedKFold.backtest_paths(predictions, n_samples=None)` | Per-split test forecasts arranged into `n_paths` full-length out-of-sample paths |
| `purged_train_indices(label_start, label_end, test_blocks, embargo=0)` | The purging rule on its own |

`label_start[i]` and `label_end[i]` bound the period that determines sample i's label. They can be numbers or `datetime64`. `embargo` is a number of samples, or a fraction of the sample size if it is a float below 1. Without label spans every label is one sample long and purging removes nothing.

```python
cv = pc.CombinatorialPurgedKFold(6, 2, label_start=t0, label_end=t1, embargo=5)
forecasts = [model.fit(X[train], y[train]).predict(X[test]) for train, test in cv.split(X)]
paths = cv.backtest_paths(forecasts)  # shape (5, n_samples)
```

## Multiple testing (`procrustes.multiple_testing`)

| Function | Returns |
|---|---|
| `p_values_from_t(t_stats, df=None, two_sided=True)` | P-values, Normal by default |
| `bonferroni(p_values)`, `holm(p_values)`, `bhy(p_values, independent=False)` | Adjusted p-values in the input order |
| `adjust_t_statistics(t_stats, method="bhy", alpha=0.05, df=None, two_sided=True)` | `MultipleTestingResult` with `p_values`, `adjusted_p_values`, `reject`, `n_rejected`, `t_hurdle` |

`method` is `"bonferroni"`, `"holm"`, `"bhy"` or `"bh"`.
