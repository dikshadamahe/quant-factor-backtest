import pandas as pd
import numpy as np
from typing import Optional

from .constraints import PortfolioConstraints
from .weighting import PortfolioWeighting
from ..signals.generator import SignalGenerator

class PortfolioBuilder:
    """
    Constructs target portfolio weights from factor signals.

    Features:
    - Weighting schemes: 'equal', 'rank', 'volatility_scaled'
    - Long-only or Long-short
    - Configurable gross exposure & net exposure
    - Max single position limits
    - Rebalance frequency (every K days or periodic)
    """

    def __init__(
        self,
        weighting_scheme: str = "equal",
        long_short: bool = True,
        num_quantiles: int = 5,
        gross_exposure: float = 1.0,
        max_position_size: Optional[float] = 0.10,
        rebalance_frequency: int = 1, # 1 = daily rebalance, 21 = ~monthly rebalance
    ):
        self.weighting_scheme = weighting_scheme
        self.long_short = long_short
        self.num_quantiles = num_quantiles
        self.gross_exposure = gross_exposure
        self.max_position_size = max_position_size
        self.rebalance_frequency = rebalance_frequency

    def build_weights(self, factor_panel: pd.DataFrame, prices: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Constructs portfolio weights panel from factor values.
        """
        if self.weighting_scheme == "equal":
            signals = SignalGenerator.generate_quantile_signals(
                factor_panel, num_quantiles=self.num_quantiles, long_short=self.long_short
            )
            raw_weights = PortfolioWeighting.equal_weighted(signals)
        elif self.weighting_scheme == "rank":
            raw_weights = PortfolioWeighting.rank_weighted(factor_panel, long_short=self.long_short)
        elif self.weighting_scheme == "volatility_scaled":
            if prices is None:
                raise ValueError("prices DataFrame required for volatility_scaled weighting.")
            signals = SignalGenerator.generate_quantile_signals(
                factor_panel, num_quantiles=self.num_quantiles, long_short=self.long_short
            )
            raw_weights = PortfolioWeighting.volatility_scaled(signals, prices)
        else:
            raise ValueError(f"Unknown weighting scheme: {self.weighting_scheme}")

        # Apply constraints
        norm_weights = PortfolioConstraints.normalize_weights(
            raw_weights, gross_exposure=self.gross_exposure, long_short=self.long_short
        )

        if self.max_position_size is not None:
            norm_weights = PortfolioConstraints.apply_position_limits(norm_weights, max_position_size=self.max_position_size)
            norm_weights = PortfolioConstraints.normalize_weights(
                norm_weights, gross_exposure=self.gross_exposure, long_short=self.long_short
            )

        # Apply rebalance frequency sampling
        if self.rebalance_frequency > 1:
            rebal_dates = norm_weights.index[::self.rebalance_frequency]
            rebal_weights = pd.DataFrame(index=norm_weights.index, columns=norm_weights.columns)
            rebal_weights.loc[rebal_dates] = norm_weights.loc[rebal_dates]
            norm_weights = rebal_weights.ffill().fillna(0.0)

        return norm_weights.fillna(0.0)
