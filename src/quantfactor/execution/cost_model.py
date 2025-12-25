import pandas as pd
import numpy as np
from typing import Optional

from .slippage import SlippageModel

class TransactionCostModel:
    """
    Comprehensive transaction cost model:
    - Fixed commission (bps)
    - Bid/ask spread proxy (bps)
    - Slippage & market impact
    """

    def __init__(
        self,
        commission_bps: float = 1.0,
        bid_ask_spread_bps: float = 2.0,
        slippage_bps: float = 5.0,
        impact_gamma: float = 0.0,
    ):
        self.commission_rate = commission_bps / 10000.0
        self.spread_half_rate = (bid_ask_spread_bps / 2.0) / 10000.0
        self.slippage_model = SlippageModel(slippage_bps=slippage_bps, impact_gamma=impact_gamma)

    def compute_total_cost(
        self,
        weight_changes: pd.DataFrame,
        volume_panel: Optional[pd.DataFrame] = None
    ) -> pd.Series:
        """
        Calculates daily total transaction cost as percentage of portfolio equity.
        Returns a time series of daily transaction cost deductions (decimal).
        """
        abs_delta = weight_changes.abs()
        commission_cost = abs_delta * self.commission_rate
        spread_cost = abs_delta * self.spread_half_rate
        slippage_cost = self.slippage_model.compute_slippage(weight_changes, volume_panel=volume_panel)

        daily_asset_costs = commission_cost + spread_cost + slippage_cost
        # Sum across assets to get daily total portfolio cost
        daily_total_cost = daily_asset_costs.sum(axis=1)
        return daily_total_cost
