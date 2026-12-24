# Experiments in full

The README has the short version. This page holds every experiment and table. Formulas and the choices behind them are in [`PAPER.md`](../PAPER.md). `uv run python scripts/reproduce.py` rebuilds them.

## The result

On the real rule family the deflated Sharpe ratio (DSR) almost never called a skill-less winner real. In 10,000 datasets where no rule had an edge, the best rule passed DSR > 0.95 in 0.7% of them when I counted all 118 rules as trials, and in 1.2% when I used the smaller effective number of trials from the correlation adjustment. The adjustment got the count about right: the rules have an average pairwise correlation near 0.5, the adjustment turns 118 rules into about 60, and the family behaved like 41 to 63 independent trials. The test is still well below a 5% false-positive rate. To pass, the winner has to beat the expected best of the skill-less trials by 1.645 of its own standard errors, and the best of many trials rarely lands that far above its expected value.

That costs power. When I planted a true annualised Sharpe ratio of 1 in one rule, DSR > 0.95 caught it 11% of the time with N = 118 and 15% with the adjusted N. A threshold set from the null distribution itself, which does have a 5% false-positive rate (5.3% measured), caught it 32% of the time. At a true Sharpe ratio of 2 the three rates were 77%, 81% and 91%.

![Left: share of datasets where the best rule passes, with no edge and with a planted edge, for three thresholds. Right: the expected best Sharpe ratio of the family with no edge, against the two thresholds the DSR uses.](../results/family.png)

The simulated experiment says the same with independent strategies. I generated 1,000 strategies with no edge, five years of daily returns each, and picked the one with the best Sharpe ratio. It showed an annualised Sharpe ratio of 1.28, a t-statistic of 2.86 and a p-value of 0.004. Every tool that knows there were 1,000 trials called it noise: DSR 0.33, probability of backtest overfitting 0.50, Bonferroni, Holm and BHY adjusted p-values of 1, and an out-of-sample Sharpe ratio of -0.07 for the same selection rule under combinatorial cross-validation. Across 200 fresh datasets DSR never passed 0.95 on pure noise, and it passed 28% of the time when one of the 1,000 strategies had a true Sharpe ratio of 2.

The main limit: these tools only work if you count your trials honestly, and a failed DSR is weak evidence against a strategy. With five years of daily data a true Sharpe ratio of 1 among 118 related rules usually fails it.

## The real rule family

Each rule is long the US market when a fast moving average of the market index is above a slow one, and short when it is below. The fast lengths are 1 (the price itself), 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 75 and 100 days, the slow lengths 10 to 300 days, and every pair with fast below slow is a rule: 118 rules. The position is set at the close and earns the next day's market excess return. No trading costs are charged. The rules are a test bed for the statistics. I am not proposing them as a strategy.

The data are the daily market excess returns (`Mkt-RF`) from Kenneth French's data library, 1926-07-01 to 2025-12-31. I split 1929 to 2025 into 20 non-overlapping five-year windows, the same length as the simulated experiment.

To get a null in which no rule has an edge but the rules keep their real correlation, I multiplied each day's return by an independent random sign and re-ran every rule on the flipped series. A rule's position uses only past days, and the sign of the next day is independent of the past, so every rule has a true mean of exactly zero. The size of each day's move is kept, so are the fat tails and the volatility clustering. I made 500 such datasets per window. Demeaning the returns would not give a null here. Trend rules earn money from autocorrelation, and demeaning leaves it in place.

For power, I added a constant daily drift to one randomly chosen rule in each null dataset, worth an annualised Sharpe ratio of 1, 2 or 3. The "threshold from the null" column uses the 95% quantile of DSR from half of each window's null datasets and is scored on the other half.

| Planted true Sharpe | Planted rule is the best | DSR > 0.95 with N = 118 | DSR > 0.95 with adjusted N | Threshold from the null |
|---|---|---|---|---|
| none | | 0.7% | 1.2% | 5.3% |
| 1 | 79% | 10.8% | 15.0% | 32.1% |
| 2 | 100% | 76.7% | 81.2% | 91.3% |
| 3 | 100% | 98.8% | 99.2% | 99.8% |

Each row pools 10,000 datasets, except the "Threshold from the null" column, which is scored on 5,000 because the other half sets the threshold. In the other columns a share near 1% has a standard error of about 0.1 points and a share near 50% about 0.5 points. In no window did the adjusted DSR exceed 2.2% false positives.

On the real, unflipped data the best rule in most windows from 1942 to 1985 was the price against its 10-day average, with annualised Sharpe ratios from 1.4 to 2.9. It passed DSR > 0.95 in 5 of the 20 windows with N = 118 and 6 with the adjusted N, all in windows between 1942 and 1976. No window after 1985 passed. In those six windows the market return's day-to-day autocorrelation was 0.12 to 0.32. In every window since 1995 it was between -0.23 and 0.03. A rule that follows the last few days earns money from that autocorrelation, and these returns are before costs. The tools found a real pattern in the data. That does not make it tradable. Per-window numbers are in [`results/family.md`](../results/family.md).

## Cross-validation with overlapping labels

Purging matters when labels overlap in time. I checked how much on the same market data. Each day's label is the next 20 days' summed excess return, so neighbouring labels share 19 days. The features are trailing returns over 5, 20, 60 and 250 days and the trailing 20-day volatility, and the model is a 25-nearest-neighbour regression. I ran it on 1990 to 2025 and on 20 sign-randomised copies, where the label is independent of the features and any skill is leakage.

| Correlation of forecast and 20-day label | Real data | Sign-randomised, mean (standard error) |
|---|---|---|
| Shuffled 5-fold CV | 0.411 | 0.458 (0.006) |
| Combinatorial CV, 6 groups, 2 tested, no purging | 0.049 | -0.008 (0.013) |
| Same, purged and with a 20-day embargo | 0.050 | -0.007 (0.013) |
| No purging minus purged, test days within 20 days of a training group | | 0.015 (0.010) |

Shuffled k-fold leaks badly: a correlation of 0.46 where the truth is zero. Contiguous groups remove almost all of the leak on their own. Only test days at the edge of a group can share a label with a training day, and purging plus the embargo dropped 77 of about 5,865 training days per split. I could not measure a difference from purging on these data. On the edge days it was 0.015 with a standard error of 0.010, and on whole paths it was -0.001. The splitter purges correctly (the tests check it under random label spans); this experiment just shows that with six long contiguous groups the leak it prevents is small. Full table: [`results/leakage.md`](../results/leakage.md).

The 0.05 correlation on the real data is the same with and without purging, so it does not come from overlapping labels. I did not test whether it survives costs or other periods.

## The simulated experiment

| | 1,000 strategies, no edge | Same, plus one with a true Sharpe of 2 |
|---|---|---|
| Selected strategy is the real one | no | yes |
| Annualised Sharpe ratio of the selected strategy | 1.28 | 1.65 |
| Its t-statistic | 2.86 | 3.68 |
| p-value as if it were the only test | 0.0042 | 0.00023 |
| Probabilistic Sharpe ratio, benchmark 0 | 0.998 | 1.000 |
| Expected best Sharpe ratio if every trial is skill-less | 1.48 | 1.47 |
| Deflated Sharpe ratio | 0.326 | 0.650 |
| Minimum backtest length for this Sharpe ratio, years | 6.5 | 3.9 |
| Probability of backtest overfitting | 0.502 | 0.466 |
| Bonferroni and Holm adjusted p-value | 1 | 0.233 |
| BHY adjusted p-value | 1 | 1 |
| Mean annualised Sharpe ratio of the 5 combinatorial CV paths | -0.07 | 0.26 |

The returns are independent Normal draws with 1% daily volatility. Each label is one day's return, so no labels overlap and purging removes nothing in the cross-validation row; only the 5-day embargo drops training days.

Over 200 datasets per row:

| True Sharpe of the one real strategy | Winner is the real one | Single test p < 0.05 | DSR > 0.95 | Bonferroni p < 0.05 | BHY p < 0.05 | PBO mean (sd) | PBO < 0.05 |
|---|---|---|---|---|---|---|---|
| 0 | 0% | 100% | 0% | 2% | 0% | 0.50 (0.10) | 0% |
| 1 | 20% | 100% | 0% | 8% | 2% | 0.47 (0.12) | 0% |
| 2 | 89% | 100% | 28% | 70% | 49% | 0.27 (0.14) | 4% |
| 3 | 100% | 100% | 96% | 100% | 100% | 0.04 (0.06) | 71% |

DSR > 0.95 is not a 5%-level test. Under the null it passed in 0 of 200 simulated datasets and 0.7% of the real-family datasets. Read it as a conservative screen. If you need a test with a known false-positive rate, calibrate the threshold on a null like the sign-randomised one above.

The full tables are in [`results/headline.md`](../results/headline.md) and [`results/monte_carlo.md`](../results/monte_carlo.md).

## How many years the DSR needs (added 2026-12-16)

The power numbers above are all for five years of data. To see how power grows with length, I simulated a family of 118 trials with daily Normal returns and a pairwise correlation of 0.5, close to the real family's average, and planted a true Sharpe ratio in one trial the same way as in the real-family runs. The two DSR > 0.95 columns pool 2,000 datasets per cell, so a share near 50% has a standard error of about 1.1 points. The threshold from the null is the 95% quantile of the first 1,000 null datasets at that length, scored on the other 1,000, so that column rests on 1,000 datasets per cell (standard error about 1.6 points near 50%). The simulated family is simpler than the real one (equal correlations, no fat tails), but at five years it gives about the same answer: 9.2% power at a true Sharpe of 1 against 10.8% on the real family, and 77.5% at a true Sharpe of 2 against 76.7%.

| True Sharpe | Years | DSR > 0.95 with N = 118 | DSR > 0.95 with adjusted N | Threshold from the null |
|---|---|---|---|---|
| none | 1 to 20 | 1.4% to 1.8% | 2.3% to 2.9% | 3.6% to 5.6% |
| 0.5 | 20 | 8.5% | 11.7% | 18.3% |
| 1 | 5 | 9.2% | 12.8% | 17.0% |
| 1 | 10 | 32.8% | 41.2% | 50.2% |
| 1 | 20 | 76.2% | 82.0% | 87.5% |
| 1.5 | 5 | 37.2% | 45.7% | 52.3% |
| 1.5 | 10 | 85.0% | 89.4% | 92.8% |
| 2 | 2 | 19.9% | 25.9% | 32.9% |
| 2 | 5 | 77.5% | 83.0% | 87.7% |

With 118 trials, DSR > 0.95 with N = 118 does not reach 80% power for a true Sharpe of 1 even with 20 years of daily data (76.2%). It needs about 10 years for a Sharpe of 1.5 and a bit more than 5 for a Sharpe of 2. A true Sharpe of 0.5 is close to invisible at any length I tried. The adjusted N and the threshold from the null add up to 17 points of power. That shortens the data needed only a little: even the threshold from the null is at 50% after 10 years for a Sharpe of 1, and passes 80% only somewhere between 10 and 20 years. So a failed DSR on five or ten years of data says very little about a strategy with a true Sharpe near 1. Every row, and the figure, is in [`results/power_years.md`](../results/power_years.md).

![Share of simulated datasets where the best of 118 trials passes, against years of daily data, for four planted Sharpe ratios and no edge, under three thresholds.](../results/power_years.png)

`uv run python scripts/power_years.py` reruns it in under three minutes (`--fast` in seconds, to `results_fast/`). It uses no downloaded data.
