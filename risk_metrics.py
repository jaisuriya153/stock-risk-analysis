"""
risk_metrics.py
---------------
Pure statistical / probabilistic risk calculations.
Every function is self-contained and unit-testable.
"""

import numpy as np
import pandas as pd
from scipy import stats


# ── Returns ──────────────────────────────────────────────────────────────────

def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Log returns: r_t = ln(P_t / P_{t-1})"""
    return np.log(prices / prices.shift(1)).dropna()


def annualised_return(returns: pd.Series, trading_days: int = 252) -> float:
    """Geometric annualised return from daily log-returns."""
    return float(returns.mean() * trading_days)


def annualised_volatility(returns: pd.Series, trading_days: int = 252) -> float:
    """Annualised standard deviation (historical volatility)."""
    return float(returns.std() * np.sqrt(trading_days))


# ── Downside / Tail Risk ─────────────────────────────────────────────────────

def value_at_risk(
    returns: pd.Series,
    confidence: float = 0.95,
    method: str = "historical",
) -> float:
    """
    Value-at-Risk (VaR) — maximum expected loss at given confidence level.

    Parameters
    ----------
    returns    : daily log-returns
    confidence : e.g. 0.95 → 95 % VaR
    method     : 'historical' | 'parametric'

    Returns
    -------
    VaR as a positive number (loss magnitude).
    """
    if method == "historical":
        return float(-np.percentile(returns, (1 - confidence) * 100))
    elif method == "parametric":
        mu, sigma = returns.mean(), returns.std()
        z = stats.norm.ppf(1 - confidence)
        return float(-(mu + z * sigma))
    else:
        raise ValueError(f"Unknown method: {method!r}")


def conditional_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Conditional VaR / Expected Shortfall (CVaR).
    Average loss in the worst (1-confidence) fraction of days.
    """
    var = value_at_risk(returns, confidence, method="historical")
    tail = returns[returns <= -var]
    return float(-tail.mean()) if len(tail) > 0 else var


def maximum_drawdown(prices: pd.Series) -> float:
    """Largest peak-to-trough decline in the price series."""
    roll_max = prices.cummax()
    drawdown = (prices - roll_max) / roll_max
    return float(drawdown.min())


# ── Risk-Adjusted Performance ────────────────────────────────────────────────

def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.045,
    trading_days: int = 252,
) -> float:
    """Annualised Sharpe ratio."""
    excess = returns - risk_free_rate / trading_days
    return float(excess.mean() / returns.std() * np.sqrt(trading_days))


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.045,
    trading_days: int = 252,
) -> float:
    """Sortino ratio — penalises only downside volatility."""
    excess = returns.mean() * trading_days - risk_free_rate
    downside = returns[returns < 0].std() * np.sqrt(trading_days)
    return float(excess / downside) if downside != 0 else np.nan


def calmar_ratio(returns: pd.Series, prices: pd.Series) -> float:
    """Annualised return divided by maximum drawdown magnitude."""
    ann_ret = annualised_return(returns)
    mdd = abs(maximum_drawdown(prices))
    return float(ann_ret / mdd) if mdd != 0 else np.nan


# ── Distribution Diagnostics ─────────────────────────────────────────────────

def return_distribution_stats(returns: pd.Series) -> dict:
    """
    Descriptive statistics including skewness & excess kurtosis.
    Kurtosis > 0 → fat tails (leptokurtic), typical of equity returns.
    """
    return {
        "mean_daily":   round(returns.mean(), 6),
        "std_daily":    round(returns.std(), 6),
        "skewness":     round(float(stats.skew(returns)), 4),
        "kurtosis":     round(float(stats.kurtosis(returns)), 4),   # excess
        "jarque_bera_p": round(float(stats.jarque_bera(returns).pvalue), 4),
    }


# ── Correlation & Portfolio ──────────────────────────────────────────────────

def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix of daily log-returns."""
    return returns.corr()


def portfolio_volatility(
    returns: pd.DataFrame,
    weights: np.ndarray,
    trading_days: int = 252,
) -> float:
    """Annualised volatility for a weighted portfolio."""
    cov = returns.cov() * trading_days
    port_var = weights @ cov.values @ weights
    return float(np.sqrt(port_var))


def portfolio_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.95,
) -> float:
    """Historical VaR for a weighted portfolio."""
    port_ret = returns @ weights
    return value_at_risk(port_ret, confidence, method="historical")


# ── Summary Table ────────────────────────────────────────────────────────────

def full_risk_summary(
    prices: pd.DataFrame,
    risk_free_rate: float = 0.045,
) -> pd.DataFrame:
    """
    Build a single summary DataFrame with all key metrics for each stock.
    """
    rets = daily_returns(prices)
    rows = []
    for ticker in prices.columns:
        r = rets[ticker]
        p = prices[ticker]
        dist = return_distribution_stats(r)
        rows.append({
            "Ticker":         ticker,
            "Ann. Return %":  round(annualised_return(r) * 100, 2),
            "Ann. Volatility %": round(annualised_volatility(r) * 100, 2),
            "Sharpe Ratio":   round(sharpe_ratio(r, risk_free_rate), 3),
            "Sortino Ratio":  round(sortino_ratio(r, risk_free_rate), 3),
            "Calmar Ratio":   round(calmar_ratio(r, p), 3),
            "Max Drawdown %": round(maximum_drawdown(p) * 100, 2),
            "VaR 95 % (daily)": round(value_at_risk(r, 0.95) * 100, 3),
            "CVaR 95 % (daily)": round(conditional_var(r, 0.95) * 100, 3),
            "Skewness":       dist["skewness"],
            "Kurtosis":       dist["kurtosis"],
            "JB p-value":     dist["jarque_bera_p"],
        })
    return pd.DataFrame(rows).set_index("Ticker")
