# QuantFactor Architecture Specification

QuantFactor is a modular, point-in-time compliant quantitative factor research and backtesting framework built in Python.

## Core Research Pipeline

The architecture strictly enforces a unidirectional data flow to guarantee Point-In-Time (PIT) data correctness and prevent future information leakage:

```
MARKET DATA
    │
    ▼
DATA VALIDATION & CLEANING (DataValidator)
    │
    ▼
FACTOR CONSTRUCTION (Factor) ── [Winsorize / Z-Score / Rank]
    │
    ▼
SIGNAL GENERATION (SignalGenerator) ── [Quantiles / Centered Ranks]
    │
    ▼
PORTFOLIO CONSTRUCTION (PortfolioBuilder) ── [Constraints / Exposure / Rebalancing]
    │
    ▼
EXECUTION ENGINE (ExecutionEngine) ── [Execution Lag t+1 / Costs / Slippage]
    │
    ▼
BACKTEST & RISK ANALYTICS (BacktestEngine & RiskAnalytics)
    │
    ▼
STATISTICAL VALIDATION & MULTIPLE TESTING (HypothesisTesting & MultipleTestingCorrection)
    │
    ▼
WALK-FORWARD OOS VALIDATION (WalkForwardValidator)
    │
    ▼
RESEARCH REPORT & VISUAL DIAGNOSTICS (ResearchReportGenerator & ResearchPlotter)
```

## Module Responsibilities

1. **`quantfactor.data`**:
   - `MarketDataContainer`: Wide pandas DataFrames (index=date, columns=symbols) for close, open, high, low, volume, benchmark.
   - `PointInTimeAligner`: Enforces execution lag shift ($t+1$) and calculates forward returns starting at $t+1$.
   - `DataValidator`: Sorts timestamps, removes duplicates, fills isolated missing prices up to limit, drops assets with insufficient history.

2. **`quantfactor.factors`**:
   - `Factor` (ABC): Base class with raw computation contract and standard post-processing (winsorizing, z-scoring, ranking).
   - `CrossSectionalMomentum`: Price momentum $M_{i,t} = (P_{i,t-S}/P_{i,t-L}) - 1$ with optional volatility scaling.
   - `ShortTermReversal` & `RollingZScoreReversion`: Short-term mean-reversion signals.
   - `FactorTransforms`: Cross-sectional winsorization, z-score, percentile ranking, and volatility adjustment.

3. **`quantfactor.signals`**:
   - `QuantileAssigner`: Assigns assets to $N$ quantile buckets cross-sectionally per date.
   - `SignalGenerator`: Maps factor values/quantiles to long/short signals (+1, -1, 0).

4. **`quantfactor.portfolio`**:
   - `PortfolioBuilder`: Weighting schemes ('equal', 'rank', 'volatility_scaled'), gross/net exposure constraints, single position caps.

5. **`quantfactor.execution`**:
   - `TransactionCostModel`: Commission (bps), bid/ask spread (bps), linear slippage, and volume-impact models.
   - `ExecutionEngine`: Calculates weight delta ($\Delta w$), daily turnover, gross return, transaction costs, and net returns.

6. **`quantfactor.statistics`**:
   - `PerformanceMetrics`: CAGR, Volatility, Sharpe, Sortino, Calmar, Max Drawdown, Hit Rate, Profit Factor.
   - `HypothesisTesting`: Daily Rank IC (Spearman correlation), t-tests on returns, Jensen's Alpha/Beta.
   - `MultipleTestingCorrection`: Bonferroni and Benjamini-Hochberg FDR adjustments.

7. **`quantfactor.validation`**:
   - `WalkForwardValidator`: Sequential train/validation/test window rolling framework.
   - `LookaheadLeakageTester`: Automated leakage detection harness.
   - `ExperimentRegistry`: Audits factor trials to prevent data snooping (p-hacking).

8. **`quantfactor.reporting`**:
   - `ResearchPlotter`: Saves high-res matplotlib/seaborn charts to `figures/`.
   - `ResearchReportGenerator`: Compiles Markdown and HTML research reports.
