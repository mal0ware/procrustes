<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" alt="Procrustes: was your backtest stretched to fit? A bar chart of the share of 10,000 datasets in which the best of 118 trend rules passes the deflated Sharpe ratio test at 0.95. With no edge it is 0.7 percent. With a planted true Sharpe ratio of 1 it is 10.8 percent, of 2 it is 76.7 percent and of 3 it is 98.8 percent. Two other thresholds are shown beside each." width="100%">
</picture>

[![ci](https://github.com/mal0ware/procrustes/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mal0ware/procrustes/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0b7a75)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab)](pyproject.toml)
[![Tests: 243](https://img.shields.io/badge/tests-243-14212b)](#how-it-is-tested)
[![Papers: 25 of 28 numbers](https://img.shields.io/badge/papers-25%20of%2028%20numbers-c2410c)](#comparison-with-the-sources)
[![Status: research code](https://img.shields.io/badge/status-research%20code-6f7c84)](#limits)

[Run it](#run-it) &nbsp;·&nbsp; [How it works](#how-it-works) &nbsp;·&nbsp; [The result](#the-result) &nbsp;·&nbsp; [Use it](#use-it) &nbsp;·&nbsp; [Limits](#limits) &nbsp;·&nbsp; [Docs](#documentation)

</div>

Try enough versions of a trading strategy and one of them will look good. Procrustes is a Python library that checks whether your backtest was stretched to fit. It has the deflated Sharpe ratio, the probability of backtest overfitting, purged cross-validation and multiple-testing adjustments.

I tested the deflated Sharpe ratio on 118 correlated trend rules on the US stock market, in five-year windows from 1929 to 2025:

- With no real edge, it passed the best rule in 0.7% of 10,000 datasets.
- With a true Sharpe ratio of 1 planted in one rule, it caught it only 11% of the time.
- A threshold set from the null itself caught it 32% of the time, with 5.3% false positives.

So a pass means something, and a fail on five years of data is weak evidence.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/meters-dark.svg">
  <img src="assets/meters-light.svg" alt="Procrustes at a glance: 118 trend rules, 10,000 no-edge datasets per row, 243 tests, 25 of 28 worked numbers from the source papers reproduced, and daily US market returns from 1926 to 2025." width="100%">
</picture>

State of this repo (2026-12-24): a working research library, not published to PyPI. CI is green on `main`.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/mal0ware/procrustes
cd procrustes
uv sync
uv run python scripts/fetch_data.py          # one free file, no account
uv run python scripts/reproduce.py --fast    # small run, finishes in seconds
uv run pytest                                # 243 tests
```

The library matches 25 of 28 worked numbers from the source papers. PAPER.md explains the other three.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/flow-dark.svg">
  <img src="assets/flow-light.svg" alt="A table of trial returns with one column per strategy goes to four checks. The deflated Sharpe ratio asks whether the best Sharpe ratio survives the number of trials. The probability of backtest overfitting asks how often the in-sample winner lands below the out-of-sample median. Purged cross-validation keeps overlapping labels out of the training set. Multiple-testing adjustments raise the hurdle for the t-statistic." width="100%">
</picture>

Each check answers one question about the same table of trials. The library has these parts:

- Probabilistic and deflated Sharpe ratio, with the expected maximum Sharpe ratio under N trials, skewness and kurtosis terms, and an option to shrink N when the trials are correlated
- Minimum track record length and minimum backtest length
- Probability of backtest overfitting by combinatorially symmetric cross-validation, with the logit distribution, the performance degradation regression and the out-of-sample probability of loss
- Purged k-fold cross-validation with an embargo
- Combinatorial purged cross-validation, with the backtest paths rebuilt
- Bonferroni, Holm and Benjamini-Hochberg-Yekutieli adjustments on t-statistics

The library depends on numpy and scipy. The splitters work with scikit-learn (`cross_val_score`, `GridSearchCV`) without importing it. The experiments in `scripts/` also use scikit-learn and matplotlib.

To see whether the checks can be trusted, I needed a family of strategies in which no rule has an edge but the rules still move together like real ones. I made one by flipping the sign of each day's return at random.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/null-dark.svg">
  <img src="assets/null-light.svg" alt="Four steps. Take real daily market excess returns. Multiply each day by a random plus or minus one, which keeps the size of each move. Run all 118 trend rules on the flipped series, so none has an edge. Optionally add a daily drift worth a true Sharpe ratio of 1, 2 or 3 to one random rule. The small bars are an illustration, not data." width="100%">
</picture>

## The result

On the real rule family the deflated Sharpe ratio (DSR) almost never called a skill-less winner real. In 10,000 datasets where no rule had an edge, the best rule passed DSR > 0.95 in 0.7% of them when I counted all 118 rules as trials, and in 1.2% when I used the smaller effective number of trials from the correlation adjustment. The adjustment got the count about right: the rules have an average pairwise correlation near 0.5, the adjustment turns 118 rules into about 60, and the family behaved like 41 to 63 independent trials. The test is still well below a 5% false-positive rate. To pass, the winner has to beat the expected best of the skill-less trials by 1.645 of its own standard errors, and the best of many trials rarely lands that far above its expected value.

That costs power. When I planted a true annualised Sharpe ratio of 1 in one rule, DSR > 0.95 caught it 11% of the time with N = 118 and 15% with the adjusted N. A threshold set from the null distribution itself, which does have a 5% false-positive rate (5.3% measured), caught it 32% of the time. At a true Sharpe ratio of 2 the three rates were 77%, 81% and 91%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/years-dark.svg">
  <img src="assets/years-light.svg" alt="Share of simulated datasets where the best of 118 trials passes DSR above 0.95, against 1, 2, 5, 10 and 20 years of daily data. With no edge it stays near 1.5 percent. A true Sharpe ratio of 1 reaches 76 percent at 20 years. A true Sharpe ratio of 1.5 reaches 85 percent at 10 years. A true Sharpe ratio of 2 reaches 78 percent at 5 years." width="100%">
</picture>

With 118 trials, DSR > 0.95 with N = 118 does not reach 80% power for a true Sharpe of 1 even with 20 years of daily data (76.2%). It needs about 10 years for a Sharpe of 1.5 and a bit more than 5 for a Sharpe of 2. A true Sharpe of 0.5 is close to invisible at any length I tried.

On the real, unflipped data the best rule in most windows from 1942 to 1985 was the price against its 10-day average, with annualised Sharpe ratios from 1.4 to 2.9. It passed DSR > 0.95 in 5 of the 20 windows with N = 118 and 6 with the adjusted N, all in windows between 1942 and 1976. No window after 1985 passed. In those six windows the market return's day-to-day autocorrelation was 0.12 to 0.32. In every window since 1995 it was between -0.23 and 0.03. A rule that follows the last few days earns money from that autocorrelation, and these returns are before costs. The tools found a real pattern in the data. That does not make it tradable. Per-window numbers are in [`results/family.md`](results/family.md).

The main limit: these tools only work if you count your trials honestly, and a failed DSR is weak evidence against a strategy. With five years of daily data a true Sharpe ratio of 1 among 118 related rules usually fails it.

The simulated experiments, the overlapping-label cross-validation test and every table are in [`docs/experiments.md`](docs/experiments.md).

## Use it

A small example. [`docs/guide.md`](docs/guide.md) walks through the whole workflow, and [`docs/api.md`](docs/api.md) lists every function.

```python
import numpy as np
import procrustes as pc

returns = np.random.default_rng(0).standard_normal((1260, 200)) * 0.01  # T x N trials

pc.deflated_sharpe_ratio_from_returns(returns).dsr  # best column, deflated for 200 trials
pc.cscv(returns, n_blocks=16).pbo  # probability of backtest overfitting
```

## Reproduce

```
uv run python scripts/fetch_data.py
uv run python scripts/reproduce.py
```

`fetch_data.py` downloads one free file from Kenneth French's data library (no account or key) into `data/`, which is not committed. The full reproduce run takes about 11 minutes on my machine and rewrites everything in `results/` except the power by years files. `scripts/power_years.py` is a separate run that writes those. `--fast` finishes in seconds on a smaller problem and writes to `results_fast/`. Seeds are fixed, so the tables come out identical on every run with the same download.

The library rebuilds the file monthly and sometimes revises old values. `results/data_fingerprint.csv` holds the date range, the sum and a SHA-256 hash of the series I used. If yours differs, the real-data tables will differ slightly.

## Sources

- Bailey and López de Prado, "The Sharpe Ratio Efficient Frontier", Journal of Risk 15(2), 2012
- Bailey and López de Prado, "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality", Journal of Portfolio Management 40(5), 2014
- Bailey, Borwein, López de Prado and Zhu, "Pseudo-Mathematics and Financial Charlatanism", Notices of the AMS 61(5), 2014
- Bailey, Borwein, López de Prado and Zhu, "The Probability of Backtest Overfitting", Journal of Computational Finance 20(4), 2017
- Harvey, Liu and Zhu, "... and the Cross-Section of Expected Returns", Review of Financial Studies 29(1), 2016
- López de Prado, Advances in Financial Machine Learning, Wiley, 2018 (purging, embargo, combinatorial purged CV)
- Kenneth R. French, Data Library, "Fama/French 3 Factors [Daily]", for the market excess return

The formulas and worked examples come from the first five papers. `PAPER.md` gives the equation numbers and the copies used. I have not read the book; the cross-validation code is my implementation of the published idea. No code was copied from any other implementation.

## Comparison with the sources

`PAPER.md` gives every formula with its equation number and compares 28 worked numbers from the papers with what this library computes. Twenty-five agree. The three that do not:

- Bailey and López de Prado (2014) report that the expected-maximum approximation is off by about 0.006 at 1,000 trials. Against the exact integral it is off by 0.014. Their figure came from a simulation with enough noise to explain the gap.
- Bailey et al. (2017) print 12,780 splits for 16 blocks. C(16, 8) is 12,870.
- Harvey, Liu and Zhu's Table 4 reports four Holm discoveries. Computed from the table's t-statistics there are six, because the p-value of t = 2.64 is 0.829% and the table prints 0.84%, on the other side of a threshold of 0.833%. With the printed p-values the count is four.

`PAPER.md` also lists the places where a source is silent or inconsistent and the code had to choose: the expected maximum for fewer than two trials, ties and the median rank in PBO, and the last step of the BHY recursion.

## How it is tested

`uv run pytest` runs 243 tests in under a minute.

- The deflated Sharpe ratio equals the probabilistic one when there is a single trial
- The worked examples in the papers come out to the printed precision: the PSR and track-record examples, the deflated Sharpe example (0.1132 and 0.9004), the minimum backtest length figures, and Harvey, Liu and Zhu's Table 4
- PBO averages 0.5 on pure noise. It stays below 0.02 when one strategy has a per-observation Sharpe ratio of 0.3, which is about 4.8 annualised at 252 observations a year: a very large edge. The tolerances come from a simulation of the estimator's sampling distribution, described in `PAPER.md` section 9
- Under 80 random configurations of label spans, no training label overlaps a test label, the embargo is respected, and no sample is dropped that did not have to be
- The number of combinatorial paths equals (k/N) times C(N, k) for every N up to 10, and the rebuilt paths cover every sample once
- Adjusted p-values agree with the step-down and step-up rejection rules written out directly
- scikit-learn's `cross_val_score` and `GridSearchCV` accept both splitters
- The trend rules use no future data, the sign-randomised null removes a planted trend edge, and the family's DSR matches the library function
- Two runs of the reproduce script write identical tables

CI runs ruff, mypy, the data download, the tests and the fast reproduce.

## Layout

```
src/procrustes/          the library
tests/                   maths tests and experiment tests
scripts/reproduce.py     rebuilds the figures and tables in results/, except power by years
scripts/fetch_data.py    downloads the market series into data/
scripts/trend_family.py  the moving-average rule family and its null
scripts/leakage.py       the overlapping-label cross-validation experiment
scripts/power_years.py   power of the DSR against years of data (separate run)
results/                 committed figures and small tables
docs/                    guide, API reference, every experiment
assets/                  the README figures, drawn from results/*.csv
tools/                   tools/figures.py draws them (needs four font files, see its header)
PAPER.md                 citations, formulas, comparison with the sources, variants tried
```

## Limits

- These tools assume you counted your trials honestly. They cannot find trials you forgot.
- DSR > 0.95 is conservative. Its false-positive rate was 0% on simulated noise and 0.7% to 1.2% on the real rule family. Its power at a true Sharpe ratio of 1 over five years was 11% to 15% on the family and 0% among 1,000 independent strategies.
- One PBO number is noisy. On pure noise the estimate averaged 0.50, with a standard deviation of 0.10 across datasets at 1,000 strategies and 16 blocks, and 0.18 at 50 strategies and 10 blocks, where single estimates ranged from 0.06 to 0.96.
- BHY with the harmonic constant is harsher than Bonferroni on a lone discovery. In the simulated table the Bonferroni p-value is 0.23 and the BHY one is 1.
- The correlation adjustment is checked on one family only: 118 moving-average rules with an average correlation near 0.5. A family with a few tight clusters could behave differently from what one average correlation says.
- The sign-randomised null keeps the size of each day's move but destroys any link between a day's sign and the past. It is the right null for timing rules. It would not be for strategies whose edge is the mean itself.
- The real-data rules are charged no costs. The rule that passed in 1942 to 1976 trades often, and its result is not a claim that it was tradable.
- The expected-maximum formula overshoots the exact value by 0.036 at 10 trials and 0.014 at 1,000, which makes the deflated Sharpe ratio slightly too strict.
- This is research code. It is not investment advice and it does not trade.

The name: Procrustes stretched or cut his guests to fit his bed, which is what an overfitted backtest does to data.

## Documentation

- [`docs/guide.md`](docs/guide.md): the workflow, from counting trials to reading a result.
- [`docs/api.md`](docs/api.md): every function and class.
- [`docs/experiments.md`](docs/experiments.md): the rule family, the leakage test, the simulated experiment and power by years, with every table.
- [`PAPER.md`](PAPER.md): formulas with equation numbers, the comparison with the sources and every variant tried.

The name: Procrustes stretched or cut his guests to fit his bed, which is what an overfitted backtest does to data.

## Licence

MIT. See `LICENSE`.
