# Changelog

All notable changes to the QuantFactor platform will be documented in this file.

## [1.0.0] - 2026-08-11

### Added
- **Core Architecture**: Clean modular package structure separation across data, factors, signals, portfolio, execution, backtest, statistics, validation, risk, diagnostics, reporting, and CLI.
- **Point-In-Time Correctness**: `PointInTimeAligner` with explicit execution lag $t+1$, lag-shifted return accounting, and automated `LookaheadLeakageTester`.
- **Factor Engine**: `CrossSectionalMomentum`, `ExponentialMomentum`, `ShortTermReversal`, `RollingZScoreReversion`, `MovingAverageDeviation`, and extensible base `Factor`.
- **Cross-Sectional Transforms**: `FactorTransforms` implementing winsorization, cross-sectional z-score, percentile ranking, and volatility scaling.
- **Portfolio Construction**: `PortfolioBuilder` with equal, rank, and volatility weighting, gross/net exposure constraints, single position limits, and rebalance frequencies.
- **Real-World Execution Model**: `TransactionCostModel` & `ExecutionEngine` modeling commission bps, bid/ask spread proxy, linear slippage, and volume market impact.
- **Turnover & Risk Analytics**: Daily/annualized turnover metrics, VaR (95% historical & parametric), Expected Shortfall (CVaR), and Herfindahl-Hirschman Index (HHI) portfolio concentration.
- **Statistical Research Layer**: CAGR, Sharpe, Sortino, Calmar, Max Drawdown duration, Profit Factor, Rank IC (Spearman), IC decay, regression alpha/beta, and t-tests.
- **Multiple Testing Corrections**: `MultipleTestingCorrection` implementing Bonferroni FWER and Benjamini-Hochberg FDR adjustments to prevent data snooping.
- **Walk-Forward Validation**: `WalkForwardValidator` supporting rolling and expanding train/validation/test window splits.
- **Market Regime Analysis**: `RegimeAnalysis` segmenting performance across Bull/Bear trends and High/Low volatility market regimes.
- **CLI Suite**: `quantfactor` command-line tool supporting `validate-data`, `build-factors`, `run-backtest`, `run-validation`, `analyze-factor`, and `generate-report`.
- **Flagship Study**: Complete end-to-end empirical study comparing Cross-Sectional Momentum vs Short-Term Reversal with publication figures in `figures/` and report in `reports/`.
- **Automated Testing & CI**: Comprehensive 25-test suite covering data, factors, signals, execution, backtest, risk, statistics, validation, and CLI integration.
