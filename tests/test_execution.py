import pytest
import pandas as pd
import numpy as np

from quantfactor.execution.cost_model import TransactionCostModel
from quantfactor.execution.slippage import SlippageModel
from quantfactor.execution.engine import ExecutionEngine
from quantfactor.data.schema import MarketDataContainer

def test_slippage_model():
    dates = pd.date_range("2023-01-01", periods=2, freq="D")
    weight_changes = pd.DataFrame({"A": [0.10, -0.05], "B": [-0.10, 0.05]}, index=dates)

    slippage = SlippageModel(slippage_bps=10.0) # 10 bps = 0.0010
    cost = slippage.compute_slippage(weight_changes)

    # Cost for date 0: |0.10| * 0.0010 = 0.0001 per asset
    assert cost.loc[dates[0], "A"] == pytest.approx(0.0001)

def test_transaction_cost_model():
    dates = pd.date_range("2023-01-01", periods=2, freq="D")
    weight_changes = pd.DataFrame({"A": [0.5, 0.0], "B": [-0.5, 0.0]}, index=dates)

    # Commission: 1 bps, Spread half: 1 bps (spread=2 bps), Slippage: 5 bps => Total = 7 bps (0.0007)
    cost_model = TransactionCostModel(commission_bps=1.0, bid_ask_spread_bps=2.0, slippage_bps=5.0)
    total_cost_series = cost_model.compute_total_cost(weight_changes)

    # Turnover at t=0 is |0.5| + |-0.5| = 1.0
    # Expected cost = 1.0 * 0.0007 = 0.0007
    assert total_cost_series.iloc[0] == pytest.approx(0.0007)

def test_execution_engine_turnover_and_pnl():
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    close = pd.DataFrame({"A": [10.0, 11.0, 12.0], "B": [20.0, 19.0, 18.0]}, index=dates)
    data = MarketDataContainer(close=close)

    target_weights = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [-0.5, -0.5, -0.5]}, index=dates)
    cost_model = TransactionCostModel(commission_bps=10.0, bid_ask_spread_bps=0.0, slippage_bps=0.0)
    engine = ExecutionEngine(cost_model=cost_model)

    gross_ret, net_ret, turnover, costs, exec_weights = engine.execute_portfolio(
        target_weights, data, execution_lag=1
    )

    # With lag=1, exec_weights at t=0 is 0.0, at t=1 is target_weights[t=0] ([0.5, -0.5])
    assert exec_weights.loc[dates[0], "A"] == 0.0
    assert exec_weights.loc[dates[1], "A"] == 0.5

    # Asset returns at t=1: A = (11-10)/10 = +10%, B = (19-20)/20 = -5%
    # Gross return at t=1 = 0.5 * (+0.10) + (-0.5) * (-0.05) = +0.05 + 0.025 = +0.075 (7.5%)
    assert gross_ret.loc[dates[1]] == pytest.approx(0.075)

    # Net return = Gross return - Transaction costs
    assert net_ret.loc[dates[1]] < gross_ret.loc[dates[1]]
