"""Checks on the power-versus-years simulation (scripts/power_years.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import power_years as py


def test_simulated_family_has_the_set_correlation() -> None:
    r = py.simulate_family(np.random.default_rng(0), 20_000, 10, 0.5)
    c = np.corrcoef(r, rowvar=False)
    off = c[~np.eye(10, dtype=bool)]
    assert abs(off.mean() - 0.5) < 0.02


def test_power_rises_with_length_and_the_null_stays_low() -> None:
    rng = np.random.default_rng(1)
    short = py.rows_for_length(1, py.run_length(1, 60, rng, planted=(2.0,)), planted=(2.0,))
    long = py.rows_for_length(10, py.run_length(10, 60, rng, planted=(2.0,)), planted=(2.0,))
    # column 4 is the DSR > 0.95 pass rate with N
    assert short[0][4] <= 0.05 and long[0][4] <= 0.05
    assert long[1][4] > short[1][4]
    assert long[1][4] > 0.9


def test_fast_run_is_deterministic(tmp_path: Path) -> None:
    a = py.run(tmp_path / "a", fast=True, make_figure=False)
    b = py.run(tmp_path / "b", fast=True, make_figure=False)
    assert (tmp_path / "a" / "power_years.csv").read_bytes() == (
        tmp_path / "b" / "power_years.csv"
    ).read_bytes()
    assert len(a) == len(b) == 2 * (1 + len(py.PLANTED))
