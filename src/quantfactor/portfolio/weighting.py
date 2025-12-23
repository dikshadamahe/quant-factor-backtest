import pandas as pd
import numpy as np
from typing import Optional

class PortfolioWeighting:
    """
    Weighting schemes for asset signals.
    """

    @staticmethod
    def equal_weighted(signals: pd.DataFrame) -> pd.DataFrame:
        """
        Equal weight assigned to all non-zero active signals.
        """
        return signals.copy()

    @staticmethod
    def rank_weighted(factor_panel: pd.DataFrame, long_short: bool = True) -> pd.DataFrame:
        """
        Weights proportional to centered cross-sectional ranks.
        """
        ranks = factor_panel.rank(axis=1, pct=True, ascending=True)
        if long_short:
            centered = ranks - ranks.mean(axis=0)
            return centered
        return ranks

    @staticmethod
    def volatility_scaled(
        signals: pd.DataFrame,
        prices: pd.DataFrame,
        vol_window: int = 60
    ) -> pd.DataFrame:
        """
        Scales signals inversely by asset rolling volatility.
        """
        returns = prices.pct_change(fill_method=None)
        rolling_vol = returns.rolling(window=vol_window, min_periods=max(5, vol_window // 2)).std() * np.sqrt(252)
        rolling_vol = rolling_vol.replace(0.0, np.nan)
        scaled_signals = signals / rolling_vol
        return scaled_signals
