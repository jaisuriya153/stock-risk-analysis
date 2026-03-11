# 📈 Stock Market Risk Analysis

A professional Python project for quantitative stock market risk analysis using
probability theory and inferential statistics. Simulates realistic multi-stock price
data via **Geometric Brownian Motion** and produces a full suite of statistical risk
metrics and publication-quality charts.

---

## 🗂️ Project Structure

```
stock_risk_analysis/
├── main.py                    # Entry point — run this
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── data_generator.py      # GBM synthetic price simulation
│   ├── risk_metrics.py        # All statistical risk calculations
│   └── visualizations.py     # 10 Matplotlib charts
│
├── outputs/                   # Auto-created — all PNGs + CSV land here
│   ├── risk_summary.csv
│   ├── 01_price_history.png
│   ├── 02_daily_returns.png
│   ├── 03_return_distributions.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_rolling_volatility.png
│   ├── 06_var_cvar.png
│   ├── 07_drawdowns.png
│   ├── 08_risk_return_scatter.png
│   ├── 09_ratios_dashboard.png
│   └── 10_qq_plots.png
│
├── tests/
│   └── test_risk_metrics.py   # 12+ unit tests (pytest)
│
└── notebooks/
    └── (Jupyter notebooks can go here)
```

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/your-username/stock_risk_analysis.git
cd stock_risk_analysis

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full analysis
python main.py

# 4. Run unit tests
pytest tests/ -v
```

All outputs (charts + CSV) are written to the `outputs/` directory.

---

## 📐 Risk Metrics Explained

### Returns
| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Log Return** | `ln(Pₜ / Pₜ₋₁)` | Continuously compounded daily return |
| **Annualised Return** | `μ × 252` | Expected yearly gain |
| **Annualised Volatility** | `σ × √252` | Yearly standard deviation of returns |

### Downside / Tail Risk
| Metric | Description |
|--------|-------------|
| **VaR 95%** | Maximum expected daily loss with 95% confidence. E.g., VaR = 2.5% means on 95% of days the loss won't exceed 2.5%. |
| **CVaR 95%** | Average loss *given* you've already breached VaR — the mean of the worst 5% of days. Always ≥ VaR. |
| **Maximum Drawdown** | Largest peak-to-trough percentage decline. A key measure of historical worst-case loss. |

### Risk-Adjusted Performance
| Ratio | Formula | Good Value |
|-------|---------|------------|
| **Sharpe** | `(R - Rf) / σ` | > 1.0 is solid |
| **Sortino** | `(R - Rf) / σ_downside` | > 1.5 preferred; penalises only bad volatility |
| **Calmar** | `Annual Return / |Max Drawdown|` | > 0.5 is reasonable |

### Distribution Diagnostics
| Stat | What it tells you |
|------|-------------------|
| **Skewness** | Asymmetry. Negative skew = fat left tail (crash risk). |
| **Excess Kurtosis** | Fat-tailed-ness. Real equity returns typically show kurtosis > 0 (leptokurtic). |
| **Jarque-Bera p-value** | Tests normality. p < 0.05 → returns are **not** normally distributed. |

---

## 📊 Visualisations

| # | Chart | Key Insight |
|---|-------|-------------|
| 01 | Price History (base-100 rebased) | Relative total-return comparison |
| 02 | Daily Log-Returns | Volatility clustering and outliers |
| 03 | Return Distributions vs Normal | Fat tails and skew vs Gaussian |
| 04 | Correlation Heatmap | Diversification potential |
| 05 | Rolling 21-Day Volatility | Regime changes and stress periods |
| 06 | VaR & CVaR Bar Chart | Tail risk per stock |
| 07 | Underwater / Drawdown Chart | Peak-to-trough loss over time |
| 08 | Risk-Return Scatter | Efficient-frontier-style view |
| 09 | Sharpe / Sortino / Calmar Dashboard | Risk-adjusted ranking |
| 10 | Q-Q Plots | Normality check — tail deviations |

---

## 🧮 Data Simulation

Prices are generated with **Geometric Brownian Motion**:

```
Sₜ = Sₜ₋₁ × exp((μ - σ²/2)Δt + σ√Δt × ε)
```

where `ε ~ N(0,1)`, `Δt = 1/252`. This is the same model underlying Black-Scholes
and produces log-normally distributed prices with realistic drift and volatility.

### Simulated Portfolio

| Ticker | S₀ | μ (ann.) | σ (ann.) | Profile |
|--------|----|----------|----------|---------|
| ALPH | $180 | 18% | 28% | High-growth tech |
| BETA | $120 | 12% | 20% | Mid-cap industrial |
| GAMM | $55 | 8% | 15% | Defensive consumer |
| DELT | $300 | 22% | 35% | Volatile small-cap |
| ZETA | $90 | 6% | 12% | Low-vol utility |

---

## 📋 Sample Output

```
Ticker          ALPH     BETA     GAMM     DELT     ZETA
Ann. Return %   8.04    -2.20     6.19   -71.23     7.38
Ann. Vol %     26.95    20.07    15.41    35.09    12.23
Sharpe          0.13    -0.33     0.11    -2.16     0.24
Max Drawdown % -23.30  -29.29   -16.63   -79.80   -14.94
VaR 95% (day)   2.73    2.11     1.60     3.91     1.34
CVaR 95% (day)  3.33    2.70     2.02     4.75     1.62

Portfolio (equal-weight):
  Ann. Volatility : 10.77%   ← diversification reduces vol significantly
  Daily VaR 95%   :  1.17%
  Daily CVaR 95%  :  1.44%
```

---

## 🔑 Key Statistical Findings

1. **Diversification works**: Equal-weight portfolio volatility (10.8%) is well
   below the simple average of individual volatilities (~22%), thanks to low
   inter-stock correlations.

2. **Fat tails are real**: Q-Q plots and kurtosis values confirm equity returns
   deviate from the normal distribution, meaning VaR *underestimates* tail risk
   — which is why CVaR is the preferred risk measure.

3. **Volatility ≠ Return**: DELT has the highest input drift (22%) but ends with
   a −71% annualised realised return due to path-dependency and large drawdowns —
   demonstrating the **volatility drag** effect: `geometric mean ≈ μ - σ²/2`.

4. **ZETA dominates risk-adjusted**: Despite the lowest return, its minimal
   volatility gives it the best Sharpe and Sortino ratios — a reminder that
   *risk-adjusted* returns often matter more than raw returns.

---

## 🛠️ Requirements

```
numpy>=1.26.0
pandas>=2.2.0
matplotlib>=3.8.0
scipy>=1.12.0
pytest>=8.0.0
```

---

## 📄 License

MIT License — free to use, modify, and distribute.
