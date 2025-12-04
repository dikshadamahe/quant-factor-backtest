import pandas as pd
import numpy as np
from typing import Optional

from .base import Factor
from ..data.schema import MarketDataContainer

class ShortTermReversal(Factor):
    """
    Short-Term Price Reversal Factor.
    Exploits overreaction by taking long positions in recent losers and short positions in recent winners.

    Formula:
        Reversal_{i, t} = - ((Price_{i, t} / Price_{i, t - lookback}) - 1)
    """

    def __init__(
        self,
        name: str = "ShortTermReversal",
        lookback_period: int = 5,
        winsorize_bounds: Optional[tuple[float, float]] = (0.01, 0.99),
        zscore_transform: bool = True,
        rank_transform: bool = False,
    ):
        super().__init__(
            name=name,
            winsorize_bounds=winsorize_bounds,
            zscore_transform=zscore_transform,
            rank_transform=rank_transform,
            lookback_period=lookback_period,
        )
        self.lookback_period = lookback_period

    def _compute_raw(self, data: MarketDataContainer) -> pd.DataFrame:
        close = data.close
        ret = close.pct_change(self.lookback_period, fill_method=None)
        # Negated return for mean reversion signal
        return -ret


class RollingZScoreReversion(Factor):
    """
    Rolling Price Z-Score Reversal Factor.

    Formula:
        ZScore_{i, t} = - ((Price_{i, t} - Mean(Price_{i, t:t-window})) / Std(Price_{i, t:t-window}))
    """

    def __init__(
        self,
        name: str = "RollingZScoreReversion",
        window: int = 20,
        winsorize_bounds: Optional[tuple[float, float]] = (0.01, 0.99),
        zscore_transform: bool = True,
        rank_transform: bool = False,
    ):
        super().__init__(
            name=name,
            winsorize_bounds=winsorize_bounds,
            zscore_transform=zscore_transform,
            rank_transform=rank_transform,
            window=window,
        )
        self.window = window

    def _compute_raw(self, data: MarketDataContainer) -> pd.DataFrame:
        close = data.close
        rolling_mean = close.rolling(window=self.window, min_periods=max(5, self.window // 2)).mean()
        rolling_std = close.rolling(window=self.window, min_periods=max(5, self.window // 2)).std().replace(0.0, np.nan)
        z_score = (close - rolling_mean) / rolling_std
        return -z_score


class MovingAverageDeviation(Factor):
    """
    Moving Average Price Deviation Reversal Factor.

    Formula:
        Dev_{i, t} = - ((Price_{i, t} / MA(Price_{i, t}, window)) - 1)
    """

    def __init__(
        self,
        name: str = "MovingAverageDeviation",
        window: int = 50,
        winsorize_bounds: Optional[tuple[float, float]] = (0.01, 0.99),
        zscore_transform: bool = True,
        rank_transform: bool = False,
    ):
        super().__init__(
            name=name,
            winsorize_bounds=winsorize_bounds,
            zscore_transform=zscore_transform,
            rank_transform=rank_transform,
            window=window,
        )
        self.window = window

    def _compute_raw(self, data: MarketDataContainer) -> pd.DataFrame:
        close = data.close
        ma = close.rolling(window=self.window, min_periods=max(5, self.window // 2)).mean()
        dev = (close / ma) - 1.0
        return -dev
