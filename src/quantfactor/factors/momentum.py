import pandas as pd
import numpy as np
from typing import Optional

from .base import Factor
from ..data.schema import MarketDataContainer
from .transforms import FactorTransforms

class CrossSectionalMomentum(Factor):
    """
    Cross-Sectional Price Momentum Factor.

    Formula:
        Raw_Momentum_{i, t} = (Price_{i, t - skip_period} / Price_{i, t - lookback_period}) - 1

    Parameters:
        lookback_period: Total historical window length (e.g. 252 for 12-month momentum).
        skip_period: Recent window to exclude (e.g. 21 for 1-month skip to prevent short-term reversal).
        volatility_adjusted: If True, scales momentum factor by rolling asset return volatility.
    """

    def __init__(
        self,
        name: str = "CrossSectionalMomentum",
        lookback_period: int = 252,
        skip_period: int = 21,
        volatility_adjusted: bool = False,
        vol_window: int = 60,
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
            skip_period=skip_period,
            volatility_adjusted=volatility_adjusted,
            vol_window=vol_window,
        )
        self.lookback_period = lookback_period
        self.skip_period = skip_period
        self.volatility_adjusted = volatility_adjusted
        self.vol_window = vol_window

        if self.lookback_period <= self.skip_period:
            raise ValueError("lookback_period must be strictly greater than skip_period.")

    def _compute_raw(self, data: MarketDataContainer) -> pd.DataFrame:
        close = data.close
        price_t_skip = close.shift(self.skip_period)
        price_t_lookback = close.shift(self.lookback_period)

        raw_mom = (price_t_skip / price_t_lookback) - 1.0

        if self.volatility_adjusted:
            raw_mom = FactorTransforms.volatility_scale(raw_mom, close, window=self.vol_window)

        return raw_mom


class ExponentialMomentum(Factor):
    """
    Exponentially Weighted Moving Average (EWMA) Momentum Factor.
    Calculates signal based on ratio of fast EWMA to slow EWMA price.
    """

    def __init__(
        self,
        name: str = "ExponentialMomentum",
        fast_span: int = 21,
        slow_span: int = 126,
        winsorize_bounds: Optional[tuple[float, float]] = (0.01, 0.99),
        zscore_transform: bool = True,
        rank_transform: bool = False,
    ):
        super().__init__(
            name=name,
            winsorize_bounds=winsorize_bounds,
            zscore_transform=zscore_transform,
            rank_transform=rank_transform,
            fast_span=fast_span,
            slow_span=slow_span,
        )
        self.fast_span = fast_span
        self.slow_span = slow_span

    def _compute_raw(self, data: MarketDataContainer) -> pd.DataFrame:
        close = data.close
        fast_ewm = close.ewm(span=self.fast_span, min_periods=self.fast_span).mean()
        slow_ewm = close.ewm(span=self.slow_span, min_periods=self.slow_span).mean()
        return (fast_ewm / slow_ewm) - 1.0
