import pandas as pd
import numpy as np
from scipy import stats

class RiskAnalytics:
    """
    Quantitative risk modeling engine.
    """

    @staticmethod
    def historical_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Calculates Historical Value at Risk (VaR) at specified confidence level (e.g. 95%).
        Returns VaR as a positive fraction loss.
        """
        clean_ret = returns.dropna()
        if len(clean_ret) == 0:
            return 0.0
        cutoff = 1.0 - confidence_level
        var_val = np.percentile(clean_ret, cutoff * 100.0)
        return float(abs(min(0.0, var_val)))

    @staticmethod
    def parametric_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Calculates Parametric (Gaussian) Value at Risk (VaR).
        """
        clean_ret = returns.dropna()
        if len(clean_ret) < 2:
            return 0.0
        mu = clean_ret.mean()
        sigma = clean_ret.std()
        z = stats.norm.ppf(1.0 - confidence_level)
        var_val = mu + z * sigma
        return float(abs(min(0.0, var_val)))

    @staticmethod
    def expected_shortfall(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Calculates Expected Shortfall (CVaR / Tail Loss) at specified confidence level.
        """
        clean_ret = returns.dropna()
        if len(clean_ret) == 0:
            return 0.0
        cutoff = 1.0 - confidence_level
        var_val = np.percentile(clean_ret, cutoff * 100.0)
        tail_returns = clean_ret[clean_ret <= var_val]
        if len(tail_returns) == 0:
            return float(abs(var_val))
        return float(abs(tail_returns.mean()))

    @staticmethod
    def portfolio_exposures(executed_weights: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """
        Calculates time series of Gross Exposure and Net Exposure.
        Gross = sum(|w_i|)
        Net = sum(w_i)
        """
        gross = executed_weights.abs().sum(axis=1)
        net = executed_weights.sum(axis=1)
        return gross, net

    @staticmethod
    def concentration_hhi(executed_weights: pd.DataFrame) -> pd.Series:
        """
        Calculates Herfindahl-Hirschman Index (HHI) concentration metric:
        HHI = sum( (w_i / gross_exposure)^2 )
        """
        gross = executed_weights.abs().sum(axis=1).replace(0.0, np.nan)
        normalized_w = executed_weights.div(gross, axis=0).fillna(0.0)
        hhi = (normalized_w ** 2).sum(axis=1)
        return hhi.fillna(0.0)

    @classmethod
    def compute_risk_summary(
        cls,
        returns: pd.Series,
        executed_weights: pd.DataFrame,
        confidence_level: float = 0.95
    ) -> dict[str, float]:
        """
        Generates full quantitative risk report dictionary.
        """
        gross, net = cls.portfolio_exposures(executed_weights)
        hhi = cls.concentration_hhi(executed_weights)

        return {
            "historical_var_95": cls.historical_var(returns, confidence_level=confidence_level),
            "parametric_var_95": cls.parametric_var(returns, confidence_level=confidence_level),
            "expected_shortfall_95": cls.expected_shortfall(returns, confidence_level=confidence_level),
            "avg_gross_exposure": float(gross.mean()),
            "avg_net_exposure": float(net.mean()),
            "avg_hhi_concentration": float(hhi.mean()),
            "max_hhi_concentration": float(hhi.max()),
        }
