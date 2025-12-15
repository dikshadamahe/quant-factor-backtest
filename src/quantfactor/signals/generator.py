import pandas as pd
import numpy as np
from .quantiles import QuantileAssigner

class SignalGenerator:
    """
    Transforms factor values into actionable target asset signals.
    """

    @staticmethod
    def generate_quantile_signals(
        factor_panel: pd.DataFrame,
        num_quantiles: int = 5,
        long_short: bool = True
    ) -> pd.DataFrame:
        """
        Generates raw quantile signals:
        - Long-Short: +1.0 for top quantile (Q_N), -1.0 for bottom quantile (Q_1), 0.0 otherwise.
        - Long-Only: +1.0 for top quantile (Q_N), 0.0 otherwise.
        """
        q_panel = QuantileAssigner.assign_quantiles(factor_panel, num_quantiles=num_quantiles)
        signals = pd.DataFrame(0.0, index=factor_panel.index, columns=factor_panel.columns)

        signals[q_panel == num_quantiles] = 1.0
        if long_short:
            signals[q_panel == 1] = -1.0

        # Preserve NaN mask where original factor was missing
        signals[factor_panel.isna()] = np.nan
        return signals

    @staticmethod
    def generate_rank_signals(factor_panel: pd.DataFrame, long_short: bool = True) -> pd.DataFrame:
        """
        Generates signals centered on zero based on cross-sectional factor ranks.
        Signal = rank - 0.5 (scaled to [-0.5, +0.5]).
        """
        ranks = factor_panel.rank(axis=1, pct=True, ascending=True)
        if long_short:
            signals = ranks - 0.5
        else:
            signals = ranks
        signals[factor_panel.isna()] = np.nan
        return signals
