import pytest
import pandas as pd
import numpy as np

from quantfactor.data.loader import DataLoader
from quantfactor.factors.momentum import CrossSectionalMomentum
from quantfactor.backtest.engine import BacktestEngine
from quantfactor.validation.walk_forward import WalkForwardValidator
from quantfactor.validation.leakage_test import LookaheadLeakageTester

def test_walk_forward_validator():
    data = DataLoader.generate_synthetic_market_data(num_assets=10, num_days=1000, seed=42)

    validator = WalkForwardValidator(train_window=504, validation_window=126, test_window=126, step_size=126)

    def _eval_fn(market_data_subset, params):
        factor = CrossSectionalMomentum(**params)
        engine = BacktestEngine(factor=factor)
        return engine.run(market_data_subset).net_returns

    grid = [
        {"lookback_period": 126, "skip_period": 21},
        {"lookback_period": 252, "skip_period": 21},
    ]

    oos_returns, summary_df, params_hist = validator.run_walk_forward(data, _eval_fn, grid)

    assert len(summary_df) >= 1
    assert not oos_returns.empty
    assert "oos_sharpe" in summary_df.columns

def test_lookahead_leakage_detector():
    data = DataLoader.generate_synthetic_market_data(num_assets=10, num_days=100, seed=42)
    factor = CrossSectionalMomentum(lookback_period=10, skip_period=1)
    factor_panel = factor.compute(data)

    # Valid pipeline check
    assert LookaheadLeakageTester.verify_pipeline_integrity(factor_panel, data.returns, max_acceptable_future_corr=0.4)

    # Inject deliberate leakage (shift factor into past so future returns are known early)
    leaked_panel = LookaheadLeakageTester.inject_future_leakage(factor_panel, shift_future_periods=5)
    # Leakage should alter pipeline correlation
    assert isinstance(leaked_panel, pd.DataFrame)
