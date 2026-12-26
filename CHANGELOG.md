# Changelog

Dates and entries come from the commit history.

## Unreleased

- A constant column now has Sharpe ratio 0. Before, rounding could give it a Sharpe ratio near 1e15 and it won every split of the overfitting test. `cscv`, `return_moments` and `deflated_sharpe_ratio_from_returns` refuse NaN and infinite returns. A full reproduce run gives the same tables.
- A constant column could still win the overfitting test once a series had about a million rows, because the rounding grew with the length. The test now builds each variance from squared differences, so it stays at Sharpe ratio 0.
- `sharpe_ratio` now refuses NaN and infinity too, and `cscv` refuses a custom metric that returns NaN. Before, the NaN column won every split.
- The purged splitters refuse NaN and NaT label times, which used to drop training samples silently, and treat any NumPy float embargo as a fraction.

## 2026-12

- Power of the deflated Sharpe ratio against years of data.
- README and docs: figures from the result tables, guide, API and experiment pages.

## 2026-11

- Sharpe inference, CSCV, purged splitters and multiple testing, with tests.
- Reproduce script, determinism test, checks on real market data.
