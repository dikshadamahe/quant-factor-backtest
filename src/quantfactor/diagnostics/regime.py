import pandas as pd
import numpy as np

class RegimeAnalysis:
    """
    Market Regime Classifier & Conditional Performance Analyzer.
    """

    @staticmethod
    def classify_trend_regime(benchmark: pd.Series, window: int = 200) -> pd.Series:
        """
        Classifies dates into 'Bull' (price > MA_200) or 'Bear' (price <= MA_200).
        """
        ma = benchmark.rolling(window=window, min_periods=window // 2).mean()
        regime = pd.Series("Unknown", index=benchmark.index)
        regime[benchmark > ma] = "Bull"
        regime[benchmark <= ma] = "Bear"
        return regime

    @staticmethod
    def classify_volatility_regime(benchmark: pd.Series, window: int = 60) -> pd.Series:
        """
        Classifies dates into 'High_Vol' or 'Low_Vol' relative to median benchmark volatility.
        """
        bench_ret = benchmark.pct_change(fill_method=None)
        rolling_vol = bench_ret.rolling(window=window, min_periods=window // 2).std() * np.sqrt(252)
        med_vol = rolling_vol.median()

        regime = pd.Series("Unknown", index=benchmark.index)
        regime[rolling_vol > med_vol] = "High_Vol"
        regime[rolling_vol <= med_vol] = "Low_Vol"
        return regime

    @classmethod
    def analyze_regime_performance(
        cls,
        strategy_returns: pd.Series,
        benchmark: pd.Series
    ) -> pd.DataFrame:
        """
        Decomposes strategy returns across Bull/Bear and High_Vol/Low_Vol regimes.
        """
        trend_reg = cls.classify_trend_regime(benchmark)
        vol_reg = cls.classify_volatility_regime(benchmark)

        df = pd.DataFrame({
            "returns": strategy_returns,
            "trend": trend_reg,
            "volatility": vol_reg,
        }).dropna()

        records = []
        for reg_col in ["trend", "volatility"]:
            for reg_name, group in df.groupby(reg_col):
                if reg_name == "Unknown" or len(group) < 10:
                    continue
                ret_grp = group["returns"]
                ann_ret = (1.0 + ret_grp.mean()) ** 252 - 1.0
                ann_vol = ret_grp.std() * np.sqrt(252)
                sharpe = (ret_grp.mean() / ret_grp.std() * np.sqrt(252)) if ann_vol > 0 else 0.0
                records.append({
                    "regime_type": reg_col.capitalize(),
                    "regime": reg_name,
                    "count_days": len(ret_grp),
                    "mean_daily_return_bps": float(ret_grp.mean() * 10000.0),
                    "annualized_return": float(ann_ret),
                    "annualized_volatility": float(ann_vol),
                    "sharpe_ratio": float(sharpe),
                })

        return pd.DataFrame(records)
