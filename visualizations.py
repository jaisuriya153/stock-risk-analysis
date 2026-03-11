"""
visualizations.py
-----------------
All Matplotlib charts for the stock risk analysis project.
Each function saves a PNG to `output_dir` and returns the Figure.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
from scipy import stats
from pathlib import Path

# ── Style ─────────────────────────────────────────────────────────────────────
PALETTE = ["#2D6A4F", "#40916C", "#52B788", "#74C69D",
           "#95D5B2", "#B7E4C7", "#D8F3DC"]
ACCENT  = "#1B4332"
BG      = "#F8FAF9"
RED     = "#C1121F"
ORANGE  = "#E85D04"

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    BG,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

pct_fmt = FuncFormatter(lambda x, _: f"{x:.0%}")
pct2_fmt = FuncFormatter(lambda x, _: f"{x:.1%}")


def _save(fig: plt.Figure, path: Path, name: str) -> Path:
    out = path / name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── 1. Price History ──────────────────────────────────────────────────────────
def plot_price_history(prices: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.suptitle("Simulated Stock Price History", fontsize=15, fontweight="bold",
                 color=ACCENT)

    for i, col in enumerate(prices.columns):
        norm = prices[col] / prices[col].iloc[0] * 100        # base-100 rebased
        ax.plot(prices.index, norm, color=PALETTE[i], linewidth=1.8, label=col)

    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}"))
    ax.set_ylabel("Rebased Price (Start = 100)", color=ACCENT)
    ax.set_xlabel("")
    ax.legend(frameon=False, ncol=5)
    ax.set_facecolor(BG)
    return _save(fig, output_dir, "01_price_history.png")


# ── 2. Daily Returns ──────────────────────────────────────────────────────────
def plot_daily_returns(returns: pd.DataFrame, output_dir: Path) -> Path:
    n = len(returns.columns)
    fig, axes = plt.subplots(n, 1, figsize=(13, 2.8 * n), sharex=True)
    fig.suptitle("Daily Log-Returns", fontsize=15, fontweight="bold", color=ACCENT)

    for ax, (col, c) in zip(axes, zip(returns.columns, PALETTE)):
        ax.fill_between(returns.index, returns[col], 0,
                        where=returns[col] >= 0, color=c, alpha=0.7)
        ax.fill_between(returns.index, returns[col], 0,
                        where=returns[col] < 0,  color=RED, alpha=0.5)
        ax.set_ylabel(col, color=ACCENT, fontsize=9)
        ax.yaxis.set_major_formatter(pct2_fmt)

    plt.tight_layout()
    return _save(fig, output_dir, "02_daily_returns.png")


# ── 3. Return Distributions ───────────────────────────────────────────────────
def plot_return_distributions(returns: pd.DataFrame, output_dir: Path) -> Path:
    cols = returns.columns
    n    = len(cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.5))
    fig.suptitle("Return Distributions vs Normal", fontsize=15,
                 fontweight="bold", color=ACCENT)

    for ax, (col, c) in zip(axes, zip(cols, PALETTE)):
        r = returns[col].dropna()
        ax.hist(r, bins=40, density=True, color=c, alpha=0.75, edgecolor="white")
        xr = np.linspace(r.min(), r.max(), 300)
        ax.plot(xr, stats.norm.pdf(xr, r.mean(), r.std()),
                color=ACCENT, linewidth=2, label="Normal")
        ax.set_title(col, color=ACCENT, fontsize=11)
        ax.xaxis.set_major_formatter(pct2_fmt)
        ax.legend(frameon=False, fontsize=8)

    plt.tight_layout()
    return _save(fig, output_dir, "03_return_distributions.png")


# ── 4. Correlation Heatmap ────────────────────────────────────────────────────
def plot_correlation_heatmap(corr: pd.DataFrame, output_dir: Path) -> Path:
    import matplotlib.colors as mcolors
    cmap = plt.cm.RdYlGn

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle("Return Correlation Matrix", fontsize=15,
                 fontweight="bold", color=ACCENT)

    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = range(len(corr.columns))
    ax.set_xticks(ticks); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(ticks); ax.set_yticklabels(corr.columns)

    for i in range(len(corr)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=10, color="black")

    return _save(fig, output_dir, "04_correlation_heatmap.png")


# ── 5. Volatility (Rolling 21-day) ───────────────────────────────────────────
def plot_rolling_volatility(returns: pd.DataFrame, output_dir: Path,
                            window: int = 21) -> Path:
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.suptitle(f"Rolling {window}-Day Annualised Volatility",
                 fontsize=15, fontweight="bold", color=ACCENT)

    for col, c in zip(returns.columns, PALETTE):
        rv = returns[col].rolling(window).std() * np.sqrt(252)
        ax.plot(returns.index, rv, color=c, linewidth=1.6, label=col)

    ax.yaxis.set_major_formatter(pct_fmt)
    ax.set_ylabel("Volatility (annualised)", color=ACCENT)
    ax.legend(frameon=False, ncol=5)
    return _save(fig, output_dir, "05_rolling_volatility.png")


# ── 6. VaR & CVaR Bar Chart ───────────────────────────────────────────────────
def plot_var_cvar(summary: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Daily 95% VaR and CVaR by Stock",
                 fontsize=15, fontweight="bold", color=ACCENT)

    tickers = summary.index
    x = np.arange(len(tickers))
    w = 0.35

    var_vals  = summary["VaR 95 % (daily)"].values / 100
    cvar_vals = summary["CVaR 95 % (daily)"].values / 100

    bars1 = ax.bar(x - w/2, var_vals,  width=w, label="VaR 95%",
                   color=ORANGE, alpha=0.85)
    bars2 = ax.bar(x + w/2, cvar_vals, width=w, label="CVaR 95%",
                   color=RED,    alpha=0.85)

    ax.set_xticks(x); ax.set_xticklabels(tickers)
    ax.yaxis.set_major_formatter(pct2_fmt)
    ax.set_ylabel("Daily Loss (log-return)", color=ACCENT)
    ax.legend(frameon=False)

    for bar in [*bars1, *bars2]:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.001,
                f"{bar.get_height():.2%}", ha="center", va="bottom", fontsize=8)

    return _save(fig, output_dir, "06_var_cvar.png")


# ── 7. Drawdown Chart ─────────────────────────────────────────────────────────
def plot_drawdowns(prices: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(13, 5))
    fig.suptitle("Underwater (Drawdown) Chart",
                 fontsize=15, fontweight="bold", color=ACCENT)

    for col, c in zip(prices.columns, PALETTE):
        roll_max  = prices[col].cummax()
        drawdown  = (prices[col] - roll_max) / roll_max
        ax.fill_between(prices.index, drawdown, 0, alpha=0.35, color=c, label=col)
        ax.plot(prices.index, drawdown, color=c, linewidth=0.8)

    ax.yaxis.set_major_formatter(pct2_fmt)
    ax.set_ylabel("Drawdown from Peak", color=ACCENT)
    ax.legend(frameon=False, ncol=5)
    return _save(fig, output_dir, "07_drawdowns.png")


# ── 8. Risk-Return Scatter ────────────────────────────────────────────────────
def plot_risk_return(summary: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle("Risk-Return Profile",
                 fontsize=15, fontweight="bold", color=ACCENT)

    x = summary["Ann. Volatility %"].values
    y = summary["Ann. Return %"].values

    for i, (ticker, xi, yi) in enumerate(zip(summary.index, x, y)):
        ax.scatter(xi, yi, color=PALETTE[i], s=140, zorder=5, edgecolors=ACCENT, lw=0.8)
        ax.annotate(ticker, (xi, yi), textcoords="offset points",
                    xytext=(7, 4), fontsize=10, color=ACCENT)

    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Annualised Volatility (%)", color=ACCENT)
    ax.set_ylabel("Annualised Return (%)",     color=ACCENT)
    return _save(fig, output_dir, "08_risk_return_scatter.png")


# ── 9. Sharpe / Sortino / Calmar Dashboard ────────────────────────────────────
def plot_ratios_dashboard(summary: pd.DataFrame, output_dir: Path) -> Path:
    ratios = ["Sharpe Ratio", "Sortino Ratio", "Calmar Ratio"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Risk-Adjusted Performance Ratios",
                 fontsize=15, fontweight="bold", color=ACCENT)

    for ax, ratio in zip(axes, ratios):
        vals = summary[ratio].fillna(0)
        colors = [PALETTE[i] if v >= 0 else RED for i, v in enumerate(vals)]
        bars = ax.bar(summary.index, vals, color=colors, alpha=0.85, edgecolor="white")
        ax.axhline(0, color=ACCENT, linewidth=0.8)
        ax.set_title(ratio, color=ACCENT, fontsize=11)
        ax.set_xticklabels(summary.index, rotation=30, ha="right")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.02 * (1 if v >= 0 else -1),
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    return _save(fig, output_dir, "09_ratios_dashboard.png")


# ── 10. QQ-Plot (normality check) ─────────────────────────────────────────────
def plot_qq(returns: pd.DataFrame, output_dir: Path) -> Path:
    n = len(returns.columns)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.5))
    fig.suptitle("Q-Q Plots (vs Normal) — Fat Tails Visible",
                 fontsize=15, fontweight="bold", color=ACCENT)

    for ax, (col, c) in zip(axes, zip(returns.columns, PALETTE)):
        r = returns[col].dropna()
        (osm, osr), (slope, intercept, _) = stats.probplot(r, dist="norm")
        ax.scatter(osm, osr, color=c, s=12, alpha=0.6)
        ax.plot(osm, slope * np.array(osm) + intercept,
                color=ACCENT, linewidth=1.5)
        ax.set_title(col, color=ACCENT, fontsize=11)
        ax.set_xlabel("Theoretical quantiles", fontsize=8)
        ax.set_ylabel("Sample quantiles", fontsize=8)

    plt.tight_layout()
    return _save(fig, output_dir, "10_qq_plots.png")
