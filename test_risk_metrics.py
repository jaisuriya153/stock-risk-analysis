"""
tests/test_risk_metrics.py
--------------------------
Unit tests for the risk_metrics module.
Run with:  pytest tests/ -v
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from risk_metrics import (
    daily_returns, annualised_return, annualised_volatility,
    value_at_risk, conditional_var, maximum_drawdown,
    sharpe_ratio, sortino_ratio, portfolio_volatility,
    return_distribution_stats,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def flat_returns():
    """Series of zeros — perfect stability."""
    return pd.Series(np.zeros(252))


@pytest.fixture
def normal_returns():
    rng = np.random.default_rng(0)
    return pd.Series(rng.normal(0.0005, 0.01, 1000))


@pytest.fixture
def sample_prices():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2023-01-02", periods=252)
    data = {"A": 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, 252)),
            "B": 100 * np.cumprod(1 + rng.normal(0.0003, 0.015, 252))}
    return pd.DataFrame(data, index=idx)


# ── daily_returns ─────────────────────────────────────────────────────────────
def test_daily_returns_shape(sample_prices):
    r = daily_returns(sample_prices)
    assert r.shape == (251, 2)          # one fewer row after diff


def test_daily_returns_flat():
    prices = pd.DataFrame({"X": np.ones(10) * 50})
    r = daily_returns(prices)
    np.testing.assert_allclose(r["X"].values, 0.0, atol=1e-10)


# ── annualised_return / volatility ────────────────────────────────────────────
def test_ann_return_zero(flat_returns):
    assert annualised_return(flat_returns) == pytest.approx(0.0)


def test_ann_volatility_zero(flat_returns):
    assert annualised_volatility(flat_returns) == pytest.approx(0.0)


def test_ann_volatility_positive(normal_returns):
    assert annualised_volatility(normal_returns) > 0


# ── VaR ───────────────────────────────────────────────────────────────────────
def test_var_historical_positive(normal_returns):
    var = value_at_risk(normal_returns, 0.95, "historical")
    assert var > 0


def test_var_parametric_positive(normal_returns):
    var = value_at_risk(normal_returns, 0.95, "parametric")
    assert var > 0


def test_var_99_gt_95(normal_returns):
    """99% VaR should be larger than 95% VaR."""
    var95 = value_at_risk(normal_returns, 0.95)
    var99 = value_at_risk(normal_returns, 0.99)
    assert var99 > var95


def test_var_unknown_method(normal_returns):
    with pytest.raises(ValueError):
        value_at_risk(normal_returns, method="unknown")


# ── CVaR ──────────────────────────────────────────────────────────────────────
def test_cvar_ge_var(normal_returns):
    var  = value_at_risk(normal_returns, 0.95)
    cvar = conditional_var(normal_returns, 0.95)
    assert cvar >= var - 1e-8            # CVaR ≥ VaR (with tiny float tolerance)


# ── Maximum Drawdown ──────────────────────────────────────────────────────────
def test_max_drawdown_monotone_up():
    """Monotonically rising prices → zero drawdown."""
    prices = pd.Series(np.linspace(100, 200, 100))
    assert maximum_drawdown(prices) == pytest.approx(0.0, abs=1e-10)


def test_max_drawdown_negative(sample_prices):
    mdd = maximum_drawdown(sample_prices["A"])
    assert mdd < 0


# ── Sharpe ────────────────────────────────────────────────────────────────────
def test_sharpe_sign(normal_returns):
    """With positive mean return the Sharpe should be positive."""
    pos_returns = pd.Series(normal_returns + 0.002)   # push mean positive
    assert sharpe_ratio(pos_returns, risk_free_rate=0.0) > 0


# ── Portfolio Volatility ───────────────────────────────────────────────────────
def test_portfolio_vol_equal_weight(sample_prices):
    r = daily_returns(sample_prices)
    w = np.array([0.5, 0.5])
    pv = portfolio_volatility(r, w)
    assert 0 < pv < 1                    # sanity bounds


# ── Distribution Stats ────────────────────────────────────────────────────────
def test_dist_stats_keys(normal_returns):
    result = return_distribution_stats(normal_returns)
    for key in ["mean_daily", "std_daily", "skewness", "kurtosis", "jarque_bera_p"]:
        assert key in result


def test_dist_stats_normal_kurtosis(normal_returns):
    """Excess kurtosis of a true Normal should be near 0."""
    result = return_distribution_stats(normal_returns)
    assert abs(result["kurtosis"]) < 0.5   # generous tolerance for finite sample
