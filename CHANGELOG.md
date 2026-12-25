# Changelog

Dates and entries come from the commit history.

## Unreleased

- A constant column now has Sharpe ratio 0. Before, rounding could give it a Sharpe ratio near 1e15 and it won every split of the overfitting test. `cscv`, `return_moments` and `deflated_sharpe_ratio_from_returns` refuse NaN and infinite returns. A full reproduce run gives the same tables.

## 2026-12

- Power of the deflated Sharpe ratio against years of data.
- README and docs: figures from the result tables, guide, API and experiment pages.

## 2026-11

- Sharpe inference, CSCV, purged splitters and multiple testing, with tests.
- Reproduce script, determinism test, checks on real market data.
