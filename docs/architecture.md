# Architecture

The library is four independent modules in `src/procrustes/`. Each takes NumPy arrays and returns values or a small frozen dataclass.

| module | what it does |
|---|---|
| `sharpe.py` | probabilistic and deflated Sharpe ratio, minimum track record and backtest length |
| `pbo.py` | probability of backtest overfitting by combinatorially symmetric cross-validation |
| `cv.py` | purged, embargoed and combinatorial splitters |
| `multiple_testing.py` | Bonferroni, Holm and BHY adjustments |

The experiments live apart from the library in `scripts/`. `reproduce.py` runs them and writes `results/`, with fixed seeds and a fingerprint of the downloaded series. `power_years.py` is a separate, longer run. CI runs the fast version of the reproduce script.

Details: [API](api.md), [experiments](experiments.md), [PAPER.md](../PAPER.md).
