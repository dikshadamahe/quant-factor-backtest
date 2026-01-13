import pandas as pd
import numpy as np
from ..signals.quantiles import QuantileAssigner
from ..statistics.hypothesis import HypothesisTesting

class FactorDiagnostics:
    """
    Research-grade factor diagnostics engine.
    """

    @staticmethod
    def compute_quantile_returns(
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        num_quantiles: int = 5,
        execution_lag: int = 1
    ) -> pd.DataFrame:
        """
        Calculates time series of average cross-sectional returns for each quantile Q1..QN.
        Returns DataFrame where columns are 'Q1', 'Q2', ..., 'QN' and 'LongShort'.
        """
        q_panel = QuantileAssigner.assign_quantiles(factor_panel, num_quantiles=num_quantiles)
        fwd_returns = returns_panel.shift(-execution_lag)

        quantile_ret_dict = {}
        for q in range(1, num_quantiles + 1):
            q_mask = q_panel == q
            # Cross-sectional average return for quantile q at date t
            q_ret = (fwd_returns * q_mask).sum(axis=1) / q_mask.sum(axis=1).replace(0, np.nan)
            quantile_ret_dict[f"Q{q}"] = q_ret

        res_df = pd.DataFrame(quantile_ret_dict)
        res_df["LongShort"] = res_df[f"Q{num_quantiles}"] - res_df["Q1"]
        return res_df.dropna(how="all")

    @staticmethod
    def compute_ic_decay(
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        max_lags: int = 20
    ) -> pd.Series:
        """
        Calculates Rank IC decay profile across forward horizon lags 1 to max_lags.
        """
        decay_dict = {}
        for lag in range(1, max_lags + 1):
            fwd_ret = returns_panel.shift(-lag)
            ic_series = HypothesisTesting.compute_ic(factor_panel, fwd_ret, method="spearman")
            decay_dict[f"lag_{lag}"] = float(ic_series.mean())

        return pd.Series(decay_dict)

    @staticmethod
    def compute_factor_autocorrelation(factor_panel: pd.DataFrame, lag: int = 1) -> float:
        """
        Calculates average cross-sectional Spearman rank correlation between factor(t) and factor(t - lag).
        High autocorrelation indicates low factor turnover.
        """
        f_current = factor_panel
        f_lagged = factor_panel.shift(lag)
        common_idx = f_current.index.intersection(f_lagged.index)

        corrs = []
        for date in common_idx:
            c_row = f_current.loc[date]
            l_row = f_lagged.loc[date]
            valid = ~(c_row.isna() | l_row.isna())
            if valid.sum() >= 5:
                corr = c_row[valid].corr(l_row[valid], method="spearman")
                corrs.append(corr)

        return float(np.nanmean(corrs)) if corrs else 0.0
