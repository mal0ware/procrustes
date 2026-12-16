"""Power of the deflated Sharpe ratio against the length of the backtest.

    uv run python scripts/power_years.py           # full run, writes results/power_years.*
    uv run python scripts/power_years.py --fast    # small run, writes results_fast/

A simulated family of 118 trials, the size of the real trend-rule family, with
daily Normal returns and an equal pairwise correlation of 0.5 (one common factor),
close to the real family's average. In each dataset no trial has an edge; for the
power rows a constant drift worth an annualised Sharpe ratio of 0.5, 1, 1.5 or 2 is
added to one randomly chosen trial, the same planting as scripts/trend_family.py.
Each dataset is scored three ways: DSR > 0.95 with N = 118, DSR > 0.95 with the
adjusted N from BLdP14 eq. (9), and the 95% quantile of the null DSR (with N) from
the first half of the null datasets at that length, applied to the second half.

No downloaded data is used. Seeds are fixed, so two runs give identical tables.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))

import trend_family as tf

FloatArray = NDArray[np.float64]

SEED = 20261216
PERIODS = 252
N_TRIALS = 118
CORRELATION = 0.5
YEARS = (1, 2, 5, 10, 20)
PLANTED = (0.5, 1.0, 1.5, 2.0)
HEADER = [
    "years",
    "planted_sharpe_ann",
    "datasets",
    "planted_trial_selected",
    "pass_raw",
    "pass_adj",
    "pass_oracle",
    "oracle_threshold",
]


def simulate_family(
    rng: np.random.Generator, n_obs: int, n_trials: int = N_TRIALS, rho: float = CORRELATION
) -> FloatArray:
    """``n_obs x n_trials`` skill-less daily returns with pairwise correlation ``rho``."""
    common = rng.standard_normal((n_obs, 1))
    own = rng.standard_normal((n_obs, n_trials))
    return math.sqrt(rho) * common + math.sqrt(1.0 - rho) * own


def run_length(
    years: int,
    reps: int,
    rng: np.random.Generator,
    planted: tuple[float, ...] = PLANTED,
    n_trials: int = N_TRIALS,
) -> dict[str, FloatArray]:
    """Null and planted DSRs for ``reps`` datasets of ``years`` years."""
    n_obs = years * PERIODS
    null_raw = np.empty(reps)
    null_adj = np.empty(reps)
    p_raw = np.empty((len(planted), reps))
    p_adj = np.empty((len(planted), reps))
    p_hit = np.empty((len(planted), reps))
    for i in range(reps):
        st = tf.family_stats(simulate_family(rng, n_obs, n_trials))
        v = tf.verdict(st)
        null_raw[i], null_adj[i] = v.dsr_raw, v.dsr_adj
        j = int(rng.integers(n_trials))
        for k, level in enumerate(planted):
            pv = tf.verdict(st, (j, level / math.sqrt(PERIODS)))
            p_raw[k, i], p_adj[k, i], p_hit[k, i] = pv.dsr_raw, pv.dsr_adj, float(pv.best == j)
    return {"null_raw": null_raw, "null_adj": null_adj, "raw": p_raw, "adj": p_adj, "hit": p_hit}


def rows_for_length(
    years: int, res: dict[str, FloatArray], planted: tuple[float, ...] = PLANTED
) -> list[list[Any]]:
    """Table rows for one length: the null row first, then one per planted level."""
    reps = res["null_raw"].size
    half = reps // 2
    thr = float(np.quantile(res["null_raw"][:half], 0.95))
    rows: list[list[Any]] = [
        [
            years,
            0.0,
            reps,
            math.nan,
            float(np.mean(res["null_raw"] > 0.95)),
            float(np.mean(res["null_adj"] > 0.95)),
            float(np.mean(res["null_raw"][half:] > thr)),
            thr,
        ]
    ]
    for k, level in enumerate(planted):
        rows.append(
            [
                years,
                level,
                reps,
                float(res["hit"][k].mean()),
                float(np.mean(res["raw"][k] > 0.95)),
                float(np.mean(res["adj"][k] > 0.95)),
                float(np.mean(res["raw"][k][half:] > thr)),
                thr,
            ]
        )
    return rows


def fmt(x: Any) -> str:
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.6g}"
    return str(x)


def figure(out: Path, rows: list[list[Any]], years: tuple[int, ...]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    titles = ("DSR > 0.95, N = 118", "DSR > 0.95, adjusted N", "Threshold from the null")
    for ax, col, title in zip(axes, (4, 5, 6), titles, strict=True):
        for level in sorted({r[1] for r in rows}):
            ys = [r[col] for r in rows if r[1] == level]
            label = "no edge" if level == 0 else f"true Sharpe {level:g}"
            ax.plot(years, ys, marker="o", label=label, ls="--" if level == 0 else "-")
        ax.set_xscale("log")
        ax.set_xticks(list(years), [str(y) for y in years])
        ax.set_xlabel("years of daily data")
        ax.set_title(title)
        ax.axhline(0.05, color="grey", lw=0.6)
        ax.axhline(0.8, color="grey", lw=0.6, ls=":")
    axes[0].set_ylabel("share of datasets where the best trial passes")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "power_years.png", dpi=120)
    plt.close(fig)


def run(out: Path, fast: bool = False, make_figure: bool = True) -> list[list[Any]]:
    out.mkdir(parents=True, exist_ok=True)
    years = (1, 5) if fast else YEARS
    reps = 40 if fast else 2000
    seeds = np.random.SeedSequence(SEED).spawn(len(years))
    rows: list[list[Any]] = []
    for y, seed in zip(years, seeds, strict=True):
        res = run_length(y, reps, np.random.default_rng(seed))
        rows += rows_for_length(y, res)
        print(f"  {y} years done ({reps} datasets)", flush=True)
    lines = [",".join(HEADER)] + [",".join(fmt(x) for x in r) for r in rows]
    (out / "power_years.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    md = [
        f"{N_TRIALS} simulated trials, daily Normal returns, pairwise correlation "
        f"{CORRELATION}, {reps} datasets per length. Share of datasets where the best "
        "trial passes.",
        "",
        "| Years | Planted true Sharpe | Planted trial is the best | DSR > 0.95 with N "
        "| DSR > 0.95 with adjusted N | Threshold from the null |",
        "|---|---|---|---|---|---|",
    ]
    for y, lv, _, hit, praw, padj, porc, _thr in rows:
        shown = "" if math.isnan(hit) else f"{hit:.0%}"
        md.append(
            f"| {y} | {'none' if lv == 0 else f'{lv:g}'} | {shown} | {praw:.1%} "
            f"| {padj:.1%} | {porc:.1%} |"
        )
    (out / "power_years.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    if make_figure:
        figure(out, rows, years)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fast", action="store_true", help="small run, seconds")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    run(root / ("results_fast" if args.fast else "results"), args.fast, not args.no_figure)


if __name__ == "__main__":
    main()
