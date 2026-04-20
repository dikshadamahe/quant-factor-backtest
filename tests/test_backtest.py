import pytest
import pandas as pd
import numpy as np

from quantfactor.data.loader import DataLoader
from quantfactor.factors.momentum import CrossSectionalMomentum
from quantfactor.backtest.engine import BacktestEngine
from quantfactor.backtest.results import BacktestResult

def test_backtest_engine_run():
    data = DataLoader.generate_synthetic_market_data(num_assets=10, num_days=100, seed=42)
    factor = CrossSectionalMomentum(lookback_period=20, skip_period=5)
    engine = BacktestEngine(factor=factor, execution_lag=1)

    result = engine.run(data, strategy_name="TestMomentum")

    assert isinstance(result, BacktestResult)
    assert len(result.net_returns) == 100
    assert result.strategy_name == "TestMomentum"
    assert "sharpe_ratio" in result.metrics
    assert "max_drawdown" in result.metrics
    assert "annualized_turnover_x" in result.metrics

def test_backtest_no_lookahead_leakage():
    data = DataLoader.generate_synthetic_market_data(num_assets=10, num_days=100, seed=42)
    factor = CrossSectionalMomentum(lookback_period=20, skip_period=5)
    engine = BacktestEngine(factor=factor, execution_lag=1)
    res = engine.run(data)

    # Verify executed weights at date t equal target weights computed strictly at or before date t-1
    target = engine.portfolio_builder.build_weights(res.factor_panel, prices=data.close)
    
    for t in range(1, 10):
        t_date = data.dates[t]
        t_prev = data.dates[t-1]
        assert (res.executed_weights.loc[t_date] == target.loc[t_prev]).all()
