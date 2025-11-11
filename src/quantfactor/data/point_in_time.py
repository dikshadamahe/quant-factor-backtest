import pandas as pd
import numpy as np

class PointInTimeAligner:
    """
    Enforces Point-In-Time (PIT) alignment to strictly eliminate Look-Ahead Bias.

    Execution Pipeline:
    Data (up to t) -> Factor (t) -> Signal (t) -> Portfolio Weight (t) -> Execution (t + lag) -> Realized Return (t + lag)
    """

    @staticmethod
    def align_factor_and_returns(
        factor_panel: pd.DataFrame,
        prices: pd.DataFrame,
        lag: int = 1,
        holding_period: int = 1
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Aligns factor values calculated at time t with forward returns starting at time t + lag over holding_period.

        Args:
            factor_panel: Wide DataFrame of factor values (index=date, columns=symbol).
            prices: Wide DataFrame of asset prices (index=date, columns=symbol).
            lag: Execution lag (default=1, trade executed at t+1 based on factor computed at t).
            holding_period: Number of periods forward return is computed over.

        Returns:
            aligned_factor: Factor panel aligned with target returns.
            aligned_returns: Forward returns realized over holding period starting at t + lag.
        """
        # Calculate forward returns over holding period
        # Forward return at date t is (Price_{t + lag + holding_period - 1} / Price_{t + lag - 1}) - 1
        forward_returns = prices.pct_change(holding_period, fill_method=None).shift(-holding_period - (lag - 1))

        # Reindex factor to match exact timestamp alignment
        common_idx = factor_panel.index.intersection(forward_returns.index)
        aligned_factor = factor_panel.loc[common_idx]
        aligned_returns = forward_returns.loc[common_idx]

        return aligned_factor, aligned_returns

    @staticmethod
    def shift_signal_for_execution(signals: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
        """
        Shifts signal panel by execution lag.
        Signal computed at date t becomes executable portfolio target at date t + lag.
        """
        if lag < 1:
            raise ValueError("Execution lag must be >= 1 to prevent look-ahead bias.")
        return signals.shift(lag)

    @staticmethod
    def detect_future_leakage(
        factor_panel: pd.DataFrame,
        returns: pd.DataFrame,
        max_future_lags: int = 5
    ) -> dict[str, float]:
        """
        Runs statistical checks to detect if factor_panel contains future information.
        Compares correlation of factor_panel at t with returns at t + k for k in [1, max_future_lags].
        If factor correlates strongly with future un-lagged returns before execution, flag potential leakage.
        """
        results = {}
        for k in range(1, max_future_lags + 1):
            future_ret = returns.shift(-k)
            # Flatten cross-sectional pairs
            valid_mask = ~(factor_panel.isna() | future_ret.isna())
            if valid_mask.sum().sum() > 0:
                corr = factor_panel[valid_mask].corrwith(future_ret[valid_mask]).mean()
                results[f"future_lag_{k}_corr"] = float(corr)
            else:
                results[f"future_lag_{k}_corr"] = 0.0
        return results
