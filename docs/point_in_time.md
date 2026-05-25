# Point-In-Time (PIT) Data Correctness & Bias Prevention

Look-ahead bias is the single most common reason why academic backtests fail in production quantitative trading. QuantFactor enforces point-in-time correctness by default.

## Prevention Mechanisms

### 1. Explicit Execution Lag ($t+1$)

Market features and signals calculated using data up to market close of date $t$ are strictly shifted by `execution_lag` (default = 1 day) before generating portfolio target weights.

$$\text{Information at } t \longrightarrow \text{Factor}(t) \longrightarrow \text{Signal}(t) \longrightarrow \text{Executed Weight}(t+1) \longrightarrow \text{Realized Return}(t+1)$$

```python
# Enforced in ExecutionEngine
executed_weights = target_weights.shift(execution_lag).fillna(0.0)
gross_returns = (executed_weights * daily_asset_returns).sum(axis=1)
```

### 2. Forward Return Calculation

When evaluating Information Coefficient (IC) or quantile returns, forward returns are computed from $t+\text{lag}$ to $t+\text{lag}+\text{holding\_period}$:

$$\text{Forward Return}_{i, t} = \frac{P_{i, t + \text{lag} + H - 1}}{P_{i, t + \text{lag} - 1}} - 1$$

This ensures that factor values computed at $t$ are evaluated strictly against returns realized *after* signals become executable.

### 3. Automated Future Leakage Auditing (`LookaheadLeakageTester`)

QuantFactor includes an automated statistical auditor that computes cross-sectional correlations between factor values at date $t$ and future un-lagged return shocks:

```python
leakage_metrics = PointInTimeAligner.detect_future_leakage(factor_panel, returns_panel, max_future_lags=5)
```

If factor $F_t$ exhibits significant non-zero correlation with returns realized prior to signal execution, the audit flags look-ahead leakage.
