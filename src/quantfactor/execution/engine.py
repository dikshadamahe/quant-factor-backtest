import pandas as pd
import numpy as np
from typing import Optional

from .cost_model import TransactionCostModel
from ..data.schema import MarketDataContainer

class ExecutionEngine:
    """
    Simulates portfolio trade execution, turnover accounting, gross returns, and net returns.
    """

    def __init__(self, cost_model: Optional[TransactionCostModel] = None):
        self.cost_model = cost_model or TransactionCostModel()

    def execute_portfolio(
        self,
        target_weights: pd.DataFrame,
        market_data: MarketDataContainer,
        execution_lag: int = 1,
    ) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.DataFrame]:
        """
        Executes target weights on market data.

        Returns:
            gross_returns: Daily portfolio return before transaction costs.
            net_returns: Daily portfolio return after transaction costs.
            turnover: Daily total portfolio turnover.
            transaction_costs: Daily cost deduction series.
            executed_weights: Time series of executed portfolio weights.
        """
        prices = market_data.close
        daily_asset_returns = prices.pct_change(fill_method=None).fillna(0.0)

        # Shift target weights by execution lag to enforce Point-In-Time execution
        executed_weights = target_weights.shift(execution_lag).fillna(0.0)

        # Calculate weight changes (turnover)
        prev_weights = executed_weights.shift(1).fillna(0.0)
        weight_changes = executed_weights - prev_weights

        # Daily turnover = sum of absolute position weight changes
        turnover = weight_changes.abs().sum(axis=1)

        # Calculate gross return at t based on weight established at t-1 (executed_weights at t)
        gross_returns = (executed_weights * daily_asset_returns).sum(axis=1)

        # Calculate transaction costs incurred on rebalance at t
        transaction_costs = self.cost_model.compute_total_cost(
            weight_changes, volume_panel=market_data.volume
        )

        # Net return = Gross return - Transaction costs
        net_returns = gross_returns - transaction_costs

        return gross_returns, net_returns, turnover, transaction_costs, executed_weights
