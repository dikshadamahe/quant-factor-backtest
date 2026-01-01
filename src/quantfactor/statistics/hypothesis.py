import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from typing import Optional

class HypothesisTesting:
    """
    Statistical hypothesis testing engine for factor alpha research.
    """

    @staticmethod
    def compute_ic(
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        method: str = "spearman"
    ) -> pd.Series:
        """
        Computes daily cross-sectional Information Coefficient (IC).

        Args:
            factor_panel: Factor values at date t.
            returns_panel: Realized returns realized from t to t+h.
            method: 'spearman' (Rank IC) or 'pearson' (Linear IC).
        """
        common_idx = factor_panel.index.intersection(returns_panel.index)
        f_sub = factor_panel.loc[common_idx]
        r_sub = returns_panel.loc[common_idx]

        ic_series = []
        for date in common_idx:
            f_row = f_sub.loc[date]
            r_row = r_sub.loc[date]
            valid = ~(f_row.isna() | r_row.isna())
            if valid.sum() >= 5:
                if method == "spearman":
                    corr, _ = stats.spearmanr(f_row[valid], r_row[valid])
                else:
                    corr, _ = stats.pearsonr(f_row[valid], r_row[valid])
                ic_series.append((date, corr))
            else:
                ic_series.append((date, np.nan))

        res_df = pd.DataFrame(ic_series, columns=["date", "ic"]).set_index("date")
        return res_df["ic"]

    @staticmethod
    def ic_statistics(ic_series: pd.Series) -> dict[str, float]:
        """
        Calculates mean IC, IC std, IC t-stat, and IC IR (Information Ratio).
        """
        clean_ic = ic_series.dropna()
        n = len(clean_ic)
        if n < 2:
            return {"mean_ic": 0.0, "std_ic": 0.0, "t_stat": 0.0, "p_value": 1.0, "ic_ir": 0.0}

        mean_ic = float(clean_ic.mean())
        std_ic = float(clean_ic.std())
        t_stat, p_val = stats.ttest_1samp(clean_ic, 0.0)
        ic_ir = mean_ic / std_ic if std_ic > 0 else 0.0

        return {
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "t_stat": float(t_stat),
            "p_value": float(p_val),
            "ic_ir": float(ic_ir * np.sqrt(252)),
        }

    @staticmethod
    def return_t_test(returns: pd.Series) -> dict[str, float]:
        """
        One-sample t-test on daily excess returns against 0.
        """
        clean_ret = pd.to_numeric(returns.dropna(), errors="coerce").dropna()
        if len(clean_ret) < 2:
            return {"mean": 0.0, "t_stat": 0.0, "p_value": 1.0}
        t_stat, p_val = stats.ttest_1samp(clean_ret.to_numpy(dtype=float), 0.0)
        return {
            "mean": float(clean_ret.mean()),
            "t_stat": float(t_stat),
            "p_value": float(p_val),
        }

    @staticmethod
    def regression_alpha_beta(returns: pd.Series, benchmark_returns: pd.Series) -> dict[str, float]:
        """
        Linear regression of strategy returns against benchmark returns to compute Jensen's Alpha and Beta.
        """
        df = pd.concat([returns, benchmark_returns], axis=1).dropna()
        if len(df) < 10:
            return {"alpha_ann": 0.0, "beta": 0.0, "r_squared": 0.0, "p_value_alpha": 1.0}

        df.columns = ["strategy", "benchmark"]
        X = sm.add_constant(df["benchmark"])
        y = df["strategy"]
        model = sm.OLS(y, X).fit()

        alpha_daily = model.params.get("const", 0.0)
        beta = model.params.get("benchmark", 0.0)
        p_val_alpha = model.pvalues.get("const", 1.0)
        r2 = model.rsquared

        return {
            "alpha_ann": float(alpha_daily * 252),
            "beta": float(beta),
            "r_squared": float(r2),
            "p_value_alpha": float(p_val_alpha),
        }
