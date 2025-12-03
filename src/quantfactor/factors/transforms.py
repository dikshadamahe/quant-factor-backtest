import pandas as pd
import numpy as np
from typing import Optional

class FactorTransforms:
    """
    Cross-sectional mathematical transformations for factor panels.
    All operations operate cross-sectionally per row (timestamp t).
    """

    @staticmethod
    def winsorize(df: pd.DataFrame, lower_quantile: float = 0.01, upper_quantile: float = 0.99) -> pd.DataFrame:
        """
        Winsorizes factor values cross-sectionally per date at lower and upper quantiles.
        """
        def _winsorize_row(row: pd.Series) -> pd.Series:
            valid = row.dropna()
            if len(valid) == 0:
                return row
            low_val = valid.quantile(lower_quantile)
            high_val = valid.quantile(upper_quantile)
            return row.clip(lower=low_val, upper=high_val)

        return df.apply(_winsorize_row, axis=1)

    @staticmethod
    def zscore(df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates cross-sectional z-score (mean=0, std=1) per date.
        """
        mean = df.mean(axis=1)
        std = df.std(axis=1).replace(0.0, np.nan)
        return df.sub(mean, axis=0).div(std, axis=0)

    @staticmethod
    def rank(df: pd.DataFrame, pct: bool = True) -> pd.DataFrame:
        """
        Calculates cross-sectional rank per date.
        """
        return df.rank(axis=1, pct=pct, ascending=True)

    @staticmethod
    def volatility_scale(df: pd.DataFrame, prices: pd.DataFrame, window: int = 60) -> pd.DataFrame:
        """
        Scales factor values by inverse rolling asset volatility.
        """
        returns = prices.pct_change(fill_method=None)
        rolling_vol = returns.rolling(window=window, min_periods=max(5, window // 2)).std() * np.sqrt(252)
        # Avoid division by zero
        rolling_vol = rolling_vol.replace(0.0, np.nan)
        return df / rolling_vol
