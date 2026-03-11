"""
main.py
-------
Entry point — orchestrates data generation, risk calculations,
visualisations, and report export.

Usage:
    python main.py
"""

import sys
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
SRC  = ROOT / "src"
OUT  = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from data_generator  import load_price_data
from risk_metrics    import (
    daily_returns, full_risk_summary,
    correlation_matrix, portfolio_volatility, portfolio_var,
    value_at_risk, conditional_var,
)
from visualizations import (
    plot_price_history, plot_daily_returns, plot_return_distributions,
    plot_correlation_heatmap, plot_rolling_volatility, plot_var_cvar,
    plot_drawdowns, plot_risk_return, plot_ratios_dashboard, plot_qq,
)

SEPARATOR = "=" * 65


def print_section(title: str) -> None:
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


def run() -> None:
    # ── 1. Load data ──────────────────────────────────────────────────────────
    print_section("Loading Price Data")
    prices = load_price_data()
    returns = daily_returns(prices)
    print(f"  Period : {prices.index[0].date()} → {prices.index[-1].date()}")
    print(f"  Stocks : {list(prices.columns)}")
    print(f"  Rows   : {len(prices):,} trading days\n")
    print(prices.tail(3).to_string())

    # ── 2. Risk summary ───────────────────────────────────────────────────────
    print_section("Per-Stock Risk Metrics")
    summary = full_risk_summary(prices)
    pd.set_option("display.float_format", "{:.3f}".format)
    print(summary.T.to_string())

    # Export CSV
    csv_path = OUT / "risk_summary.csv"
    summary.to_csv(csv_path)
    print(f"\n  ✓ Risk summary saved → {csv_path}")

    # ── 3. Correlation matrix ─────────────────────────────────────────────────
    print_section("Return Correlation Matrix")
    corr = correlation_matrix(returns)
    print(corr.round(3).to_string())

    # ── 4. Equal-weight portfolio ─────────────────────────────────────────────
    print_section("Equal-Weight Portfolio Risk")
    n = len(prices.columns)
    weights = np.full(n, 1 / n)
    port_vol = portfolio_volatility(returns, weights)
    port_var = portfolio_var(returns, weights, 0.95)
    port_ret = returns @ weights
    port_cvar = conditional_var(port_ret, 0.95)
    print(f"  Weights          : {dict(zip(prices.columns, weights.round(2)))}")
    print(f"  Ann. Volatility  : {port_vol * 100:.2f}%")
    print(f"  Daily VaR  95%   : {port_var * 100:.3f}%")
    print(f"  Daily CVaR 95%   : {port_cvar * 100:.3f}%")

    # ── 5. Visualisations ─────────────────────────────────────────────────────
    print_section("Generating Charts")
    charts = [
        ("Price history",       plot_price_history,        (prices,)),
        ("Daily returns",       plot_daily_returns,        (returns,)),
        ("Return distributions",plot_return_distributions, (returns,)),
        ("Correlation heatmap", plot_correlation_heatmap,  (corr,)),
        ("Rolling volatility",  plot_rolling_volatility,   (returns,)),
        ("VaR & CVaR",          plot_var_cvar,             (summary,)),
        ("Drawdowns",           plot_drawdowns,            (prices,)),
        ("Risk-return scatter", plot_risk_return,          (summary,)),
        ("Ratios dashboard",    plot_ratios_dashboard,     (summary,)),
        ("Q-Q plots",           plot_qq,                   (returns,)),
    ]

    for label, fn, args in charts:
        path = fn(*args, OUT)
        print(f"  ✓ {label:<28} → {path.name}")

    # ── 6. Key findings ───────────────────────────────────────────────────────
    print_section("Key Findings")
    best_sharpe = summary["Sharpe Ratio"].idxmax()
    worst_dd    = summary["Max Drawdown %"].idxmin()
    lowest_vol  = summary["Ann. Volatility %"].idxmin()
    highest_ret = summary["Ann. Return %"].idxmax()

    print(f"  Highest Sharpe   : {best_sharpe}  ({summary.loc[best_sharpe, 'Sharpe Ratio']:.2f})")
    print(f"  Highest Return   : {highest_ret}  ({summary.loc[highest_ret, 'Ann. Return %']:.1f}%)")
    print(f"  Lowest Volatility: {lowest_vol}  ({summary.loc[lowest_vol,  'Ann. Volatility %']:.1f}%)")
    print(f"  Worst Drawdown   : {worst_dd}  ({summary.loc[worst_dd,  'Max Drawdown %']:.1f}%)")

    print(f"\n{SEPARATOR}")
    print("  Analysis complete! All outputs saved to /outputs/")
    print(SEPARATOR)


if __name__ == "__main__":
    run()
