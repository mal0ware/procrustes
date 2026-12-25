"""Flat columns and missing values, which used to produce numbers instead of errors."""

import numpy as np
import pytest

from procrustes.cv import PurgedKFold
from procrustes.pbo import cscv
from procrustes.sharpe import deflated_sharpe_ratio_from_returns, return_moments, sharpe_ratio


def _returns() -> np.ndarray:
    return np.random.default_rng(0).normal(0.0, 0.01, (1000, 5))


@pytest.mark.parametrize("value", [0.0001, 0.001, 0.1, -0.003, 0.0])
def test_constant_series_has_sharpe_zero(value: float) -> None:
    for n_obs in (252, 1000):
        assert sharpe_ratio(np.full(n_obs, value)) == 0.0
    with pytest.raises(ValueError, match="zero variance"):
        return_moments(np.full(1000, value))


def test_cash_column_is_never_picked_as_best() -> None:
    r = _returns()
    r[:, 0] = 0.0001
    assert cscv(r, 8).is_performance.max() < 1.0
    assert deflated_sharpe_ratio_from_returns(r).selected != 0


def test_constant_column_stays_flat_in_a_long_series() -> None:
    r = np.random.default_rng(0).normal(0.0, 0.01, (1_000_000, 2))
    r[:, 0] = 0.0001
    res = cscv(r, 8)
    assert res.is_performance.max() < 1.0
    assert res.oos_performance.max() < 1.0


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_missing_values_are_refused(bad: float) -> None:
    r = _returns()
    r[5, 0] = bad
    for call in (lambda: cscv(r, 8), lambda: deflated_sharpe_ratio_from_returns(r)):
        with pytest.raises(ValueError, match="NaN"):
            call()
    with pytest.raises(ValueError, match="NaN"):
        return_moments(r[:, 0])
    with pytest.raises(ValueError, match="NaN"):
        sharpe_ratio(r)
    # a custom metric that cannot score a column must not win the ranking
    with pytest.raises(ValueError, match="metric returned NaN"):
        cscv(_returns(), 8, metric=lambda a: np.where(np.arange(5) == 3, np.nan, a.mean(0)))
    # label times are checked too: NaT used to drop training samples without a word
    dates = np.arange("2020-01-01", "2020-04-10", dtype="datetime64[D]")
    for start, missing in ((np.arange(100.0), np.nan), (dates, np.datetime64("NaT", "D"))):
        end = start.copy()
        end[50] = missing
        with pytest.raises(ValueError, match="NaN or NaT"):
            list(PurgedKFold(5, start, end).split(np.zeros(100)))
