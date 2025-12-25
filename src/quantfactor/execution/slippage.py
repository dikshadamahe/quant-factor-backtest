import pandas as pd
import numpy as np
from typing import Optional

class SlippageModel:
    """
    Models market impact and slippage costs.
    Supports fixed basis point slippage and market-impact proxy based on volume participation.
    """

    def __init__(self, slippage_bps: float = 5.0, impact_gamma: float = 0.0):
        self.slippage_bps = slippage_bps / 10000.0 # Convert bps to decimal
        self.impact_gamma = impact_gamma

    def compute_slippage(
        self,
        weight_changes: pd.DataFrame,
        volume_panel: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Calculates slippage loss per asset trade as fraction of portfolio value.
        Loss = |delta_w| * (slippage_bps + gamma * (|delta_w| / volume_proxy))
        """
        abs_delta = weight_changes.abs()
        linear_cost = abs_delta * self.slippage_bps

        if self.impact_gamma > 0 and volume_panel is not None:
            # Volume participation proxy
            vol_ratio = (abs_delta / (volume_panel + 1.0)).clip(upper=1.0)
            impact_cost = abs_delta * self.impact_gamma * np.sqrt(vol_ratio)
            return linear_cost + impact_cost

        return linear_cost
