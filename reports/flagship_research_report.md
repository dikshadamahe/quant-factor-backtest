# Flagship Quantitative Factor Research Study
## Cross-Sectional Momentum vs Short-Term Reversal

### Research Hypothesis
> Evaluating factor persistent alpha, transaction cost sensitivity, multiple-testing significance, and walk-forward stability across market regimes.

## Strategy Performance Comparison

| Strategy                                  | CAGR (%)   | Vol (%)   |   Sharpe |   Sortino |   Calmar | Max DD (%)   | Hit Rate (%)   | Ann. Turnover (x)   |   Total Costs (bps) |
|:------------------------------------------|:-----------|:----------|---------:|----------:|---------:|:-------------|:---------------|:--------------------|--------------------:|
| Cross-Sectional Momentum (12M-1M Vol-Adj) | 24.20%     | 4.87%     |     4.47 |      5.03 |     8.43 | 2.87%        | 49.92%         | 3.18x               |               111.3 |
| Short-Term Price Reversal (5D)            | -12.91%    | 5.79%     |    -2.36 |     -2.06 |    -0.26 | 50.30%       | 44.68%         | 77.86x              |              2725.1 |
| Rolling Z-Score Reversion (20D)           | -14.02%    | 5.63%     |    -2.65 |     -2.33 |    -0.26 | 53.78%       | 42.62%         | 58.86x              |              2060.1 |

## Statistical Hypothesis & Multiple Testing Corrections
Multiple testing corrections prevent data-snooping and false discovery (p-hacking).

| hypothesis                                |   raw_p_value |   bonferroni_p | bonferroni_sig   |    bh_fdr_p | bh_fdr_sig   | raw_sig_at_05   |
|:------------------------------------------|--------------:|---------------:|:-----------------|------------:|:-------------|:----------------|
| Cross-Sectional Momentum (12M-1M Vol-Adj) |   1.00602e-22 |    3.01805e-22 | True             | 3.01805e-22 | True         | True            |
| Short-Term Price Reversal (5D)            |   1.62738e-07 |    4.88215e-07 | True             | 1.62738e-07 | True         | True            |
| Rolling Z-Score Reversion (20D)           |   3.94591e-09 |    1.18377e-08 | True             | 5.91887e-09 | True         | True            |

## Walk-Forward Out-Of-Sample Validation
Out-of-sample window validation performance to evaluate parameter stability and over-fitting.

|   window_id | train_start         | train_end           | val_start           | val_end             | test_start          | test_end            | selected_params                                                          |   val_sharpe |   oos_cagr |   oos_volatility |   oos_sharpe |   oos_max_drawdown |
|------------:|:--------------------|:--------------------|:--------------------|:--------------------|:--------------------|:--------------------|:-------------------------------------------------------------------------|-------------:|-----------:|-----------------:|-------------:|-------------------:|
|           1 | 2020-01-01 00:00:00 | 2021-12-06 00:00:00 | 2021-12-07 00:00:00 | 2022-05-31 00:00:00 | 2022-06-01 00:00:00 | 2022-11-23 00:00:00 | {'lookback_period': 126, 'skip_period': 21, 'volatility_adjusted': True} |            0 |          0 |                0 |            0 |                  0 |
|           2 | 2020-06-25 00:00:00 | 2022-05-31 00:00:00 | 2022-06-01 00:00:00 | 2022-11-23 00:00:00 | 2022-11-24 00:00:00 | 2023-05-18 00:00:00 | {'lookback_period': 126, 'skip_period': 21, 'volatility_adjusted': True} |            0 |          0 |                0 |            0 |                  0 |
|           3 | 2020-12-18 00:00:00 | 2022-11-23 00:00:00 | 2022-11-24 00:00:00 | 2023-05-18 00:00:00 | 2023-05-19 00:00:00 | 2023-11-10 00:00:00 | {'lookback_period': 126, 'skip_period': 21, 'volatility_adjusted': True} |            0 |          0 |                0 |            0 |                  0 |
|           4 | 2021-06-14 00:00:00 | 2023-05-18 00:00:00 | 2023-05-19 00:00:00 | 2023-11-10 00:00:00 | 2023-11-13 00:00:00 | 2024-05-06 00:00:00 | {'lookback_period': 126, 'skip_period': 21, 'volatility_adjusted': True} |            0 |          0 |                0 |            0 |                  0 |
|           5 | 2021-12-07 00:00:00 | 2023-11-10 00:00:00 | 2023-11-13 00:00:00 | 2024-05-06 00:00:00 | 2024-05-07 00:00:00 | 2024-10-29 00:00:00 | {'lookback_period': 126, 'skip_period': 21, 'volatility_adjusted': True} |            0 |          0 |                0 |            0 |                  0 |

## Market Regime Decomposition
Performance evaluated across trend (Bull/Bear) and volatility (High/Low Vol) regimes.

| regime_type   | regime   |   count_days |   mean_daily_return_bps |   annualized_return |   annualized_volatility |   sharpe_ratio |
|:--------------|:---------|-------------:|------------------------:|--------------------:|------------------------:|---------------:|
| Trend         | Bear     |          460 |                 7.8486  |            0.218605 |               0.0471517 |        4.19464 |
| Trend         | Bull     |          701 |                10.3996  |            0.29944  |               0.0527014 |        4.97273 |
| Volatility    | High_Vol |          615 |                 8.18929 |            0.229104 |               0.0493233 |        4.18403 |
| Volatility    | Low_Vol  |          615 |                 9.53505 |            0.271464 |               0.0492383 |        4.88001 |

## Visual Diagnostics
### Cumulative Performance
![Cumulative Performance](momentum_vs_benchmark.png)

### Portfolio Drawdown
![Portfolio Drawdown](momentum_drawdown.png)

### Factor Quantile Performance
![Factor Quantile Performance](momentum_quantiles.png)

### Information Coefficient (Rank IC)
![Information Coefficient (Rank IC)](momentum_ic.png)

## Research Conclusion & Methodology Limitations
- **Point-in-Time Correctness**: Execution lag enforced strictly (t+1 execution on signals computed at date t).
- **Transaction Costs**: Explicitly modeled fixed commission, bid/ask spread proxy, and turnover-based slippage.
- **Limitations**: Data relies on available daily market panel; corporate actions or unmodeled intraday market impact could affect actual execution.
