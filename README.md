# QuantFactor — Quantitative Factor Research & Backtesting Platform

[![QuantFactor CI](https://github.com/dikshadamahe/quant-factor-backtest/actions/workflows/ci.yml/badge.svg)](https://github.com/dikshadamahe/quant-factor-backtest/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**QuantFactor** is a research-grade quantitative factor research, signal generation, and backtesting engine engineered in Python. It strictly enforces **Point-In-Time (PIT) data correctness**, **Look-Ahead Bias elimination**, **real-world transaction cost modeling**, **Multiple Testing corrections (Bonferroni & Benjamini-Hochberg FDR)**, **Walk-Forward Out-Of-Sample validation**, and **Market Regime decomposition**.

---

## 30-Second Platform Overview

> [!IMPORTANT]
> Most open-source backtesting frameworks suffer from silent look-ahead leakage, ignore transaction cost decay, or suffer from severe data snooping ($p$-hacking). **QuantFactor** enforces rigorous quantitative standards by default.

- **Point-In-Time (PIT) Correctness**: Enforces execution lag ($t+1$). Signals generated at date $t$ strictly execute on $t+1$.
- **Real-World Transaction Cost Model**: Models fixed commission (bps), bid/ask spread proxy, linear turnover slippage, and volume-weighted market impact.
- **Multiple Testing Corrections**: Controls Family-Wise Error Rate (FWER) and False Discovery Rate (FDR) across factor discovery trials.
- **Walk-Forward Validation**: Sequential rolling train, validation, and test window splits prevent parameter overfitting.
- **Factor Diagnostics**: Quantile return monotonicity, Rank IC decay profile, rank autocorrelation, and market regime breakdown.

---

## Core System Architecture

```mermaid
graph TD
    A["Market Data Panel<br/>(close, open, high, low, volume)"] --> B["Data Validation & Cleaning<br/>(DataValidator)"]
    B --> C["Factor Construction & Transforms<br/>(Factor / Winsorize / Z-Score / Rank)"]
    C --> D["Signal Generation<br/>(Quantiles / Centered Ranks)"]
    D --> E["Portfolio Construction & Constraints<br/>(PortfolioBuilder / Gross-Net Exposure / Caps)"]
    E --> F["Realistic Execution Engine<br/>(ExecutionEngine / Lag t+1 / Costs / Slippage)"]
    F --> G["Backtest & Risk Analytics<br/>(PerformanceMetrics & RiskAnalytics / VaR / CVaR / HHI)"]
    G --> H["Statistical Hypothesis & Multiple Testing<br/>(Bonferroni & Benjamini-Hochberg FDR)"]
    H --> I["Walk-Forward OOS Validation<br/>(WalkForwardValidator)"]
    I --> J["Research Report & Publication Plots<br/>(ResearchReportGenerator & ResearchPlotter)"]
```

---

## Point-In-Time (PIT) Execution Timeline

> [!NOTE]
> Look-ahead bias is eliminated by strictly separating feature calculation time ($t$) from trade execution time ($t+1$).

```mermaid
sequenceDiagram
    autonumber
    participant D as Market Data (up to t)
    participant F as Factor Engine (t)
    participant S as Signal & Target Weight (t)
    participant E as Execution Engine (t+1)
    participant R as Realized PnL (t+1)

    D->>F: Compute raw factor values at t
    F->>S: Apply cross-sectional transforms & target weights
    S->>E: Shift target weights by execution lag (lag=1)
    E->>R: Execute trades at t+1 price & deduct transaction costs
```

---

## Flagship Empirical Research Study

### Research Hypothesis
Evaluating factor persistent alpha, transaction cost sensitivity, multiple-testing significance, and walk-forward stability across market regimes on a multi-asset daily market panel.

### Strategy Performance Comparison (Net of Costs)

| Strategy | CAGR (%) | Vol (%) | Sharpe | Sortino | Calmar | Max DD (%) | Hit Rate (%) | Ann. Turnover (x) | Total Costs (bps) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cross-Sectional Momentum (12M-1M Vol-Adj)** | **24.20%** | **4.87%** | **4.47** | **5.03** | **8.43** | **2.87%** | **49.92%** | **3.18x** | **111.3** |
| **Short-Term Price Reversal (5D)** | -12.91% | 5.79% | -2.36 | -2.06 | -0.26 | 50.30% | 44.68% | 77.86x | 2725.1 |
| **Rolling Z-Score Reversion (20D)** | -14.02% | 5.63% | -2.65 | -2.33 | -0.26 | 53.78% | 42.62% | 58.86x | 2060.1 |

> [!TIP]
> **Key Research Finding**: Short-term price reversal factors generate attractive gross signals but suffer catastrophic decay once realistic transaction costs (5 bps slippage + 2 bps spread + 1 bps commission) are applied due to **77.86x annual turnover**. Cross-sectional momentum with 1-month skip and volatility scaling achieves low turnover (**3.18x**) and retains persistent net alpha.

---

## Statistical Hypothesis & Multiple Testing Corrections

To prevent data snooping ($p$-hacking) when screening multiple candidate factor parameter variations:

| Strategy / Factor | Raw p-value | Bonferroni Adjusted p | Bonferroni Sig | BH FDR Adjusted p | BH FDR Sig |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cross-Sectional Momentum (12M-1M)** | $1.00 \times 10^{-22}$ | $3.01 \times 10^{-22}$ | **True** | $3.01 \times 10^{-22}$ | **True** |
| **Short-Term Price Reversal (5D)** | $1.62 \times 10^{-07}$ | $4.88 \times 10^{-07}$ | **True** | $1.62 \times 10^{-07}$ | **True** |
| **Rolling Z-Score Reversion (20D)** | $3.94 \times 10^{-09}$ | $1.18 \times 10^{-08}$ | **True** | $5.91 \times 10^{-09}$ | **True** |

---

## Visual Factor Diagnostics

### 1. Cumulative Performance (Gross vs Net vs Benchmark)
![Cumulative Performance](figures/momentum_vs_benchmark.png)

### 2. Portfolio Drawdown Profile
![Portfolio Drawdown](figures/momentum_drawdown.png)

### 3. Factor Quantile Returns & Cumulative Growth
![Quantile Performance](figures/momentum_quantiles.png)

### 4. Information Coefficient (Rank IC Distribution)
![Information Coefficient](figures/momentum_ic.png)

---

## Quick Start & Usage Guide

### 1. Installation
```bash
git clone https://github.com/dikshadamahe/quant-factor-backtest.git
cd quant-factor-backtest
pip install -e .[dev]
```

### 2. CLI Execution Commands

Validate dataset schema and check missingness:
```bash
quantfactor validate-data --num-assets 50 --num-days 1260
```

Compute a factor panel across asset universe:
```bash
quantfactor build-factors --factor-name momentum
```

Analyze factor diagnostics (Rank IC, IC decay, rank autocorrelation):
```bash
quantfactor analyze-factor --factor-name momentum
```

Run backtest from YAML configuration:
```bash
quantfactor run-backtest --config configs/momentum_baseline.yaml
```

Run Walk-Forward Validation:
```bash
quantfactor run-validation --config configs/momentum_baseline.yaml
```

Run Flagship Study & Generate Complete Report:
```bash
quantfactor generate-report
```

---

## Reproducing Research Results

To reproduce all research findings, visual plots, and markdown reports from scratch:

```bash
python3 scripts/run_flagship_study.py
```

Outputs are saved to:
- **Markdown Research Report**: [`reports/flagship_research_report.md`](file:///Users/diksha/Desktop/Backtest/reports/flagship_research_report.md)
- **Publication Figures**: [`figures/`](file:///Users/diksha/Desktop/Backtest/figures/)

---

## Automated Testing & CI

Run the complete 25-test suite covering data integrity, PIT alignment, factor math, execution costs, multiple testing corrections, and walk-forward boundaries:

```bash
pytest -v --cov=quantfactor
```

---

## Methodological Limitations

1. **Daily Bar Resolution**: Order execution is evaluated at daily close/open prices; intraday order-book depth and queue priority are modeled via parametric proxies.
2. **Short Selling Fees**: Borrow fees for short positions are assumed negligible relative to transaction slippage.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
