"""
data_generator.py
-----------------
Generates synthetic (but realistic) OHLCV stock price data
using Geometric Brownian Motion (GBM) — the same stochastic
process that underpins the Black-Scholes model.
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta

# ── Reproducibility ──────────────────────────────────────────────────────────
RNG = np.random.default_rng(42)


def generate_gbm_prices(
    ticker: str,
    S0: float,
    mu: float,
    sigma: float,
    n_days: int = 504,          # ~2 trading years
    start: str = "2022-01-03",
) -> pd.DataFrame:
    """
    Simulate daily closing prices via GBM.

    Parameters
    ----------
    ticker  : stock symbol (used as column label)
    S0      : initial price
    mu      : annualised expected return (drift)
    sigma   : annualised volatility
    n_days  : number of trading days to simulate
    start   : first trading date (YYYY-MM-DD)

    Returns
    -------
    pd.DataFrame with DatetimeIndex and one column named `ticker`
    """
    dt = 1 / 252                                          # daily time step
    eps = RNG.standard_normal(n_days)
    daily_ret = np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * eps)
    prices = S0 * np.cumprod(daily_ret)

    dates = pd.bdate_range(start=start, periods=n_days)   # business days only
    return pd.DataFrame({ticker: prices}, index=dates)


# ── Portfolio of five fictional stocks ──────────────────────────────────────
STOCKS = {
    #  ticker   S0     mu      sigma
    "ALPH": (180.0, 0.18,  0.28),   # high-growth tech
    "BETA": (120.0, 0.12,  0.20),   # mid-cap industrial
    "GAMM": ( 55.0, 0.08,  0.15),   # defensive consumer staples
    "DELT": (300.0, 0.22,  0.35),   # volatile small-cap
    "ZETA": ( 90.0, 0.06,  0.12),   # low-vol utility proxy
}


def load_price_data() -> pd.DataFrame:
    """Return a combined DataFrame of daily closing prices for all stocks."""
    frames = [
        generate_gbm_prices(ticker, S0, mu, sigma)
        for ticker, (S0, mu, sigma) in STOCKS.items()
    ]
    df = pd.concat(frames, axis=1).dropna()
    return df
