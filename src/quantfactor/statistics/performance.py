import pandas as pd
import numpy as np

class PerformanceMetrics:
    """
    Computes rigorous financial performance statistics for return series.
    """

    @staticmethod
    def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
        """CAGR / Annualized compounding return."""
        clean_ret = returns.dropna()
        if len(clean_ret) == 0:
            return 0.0
        cum_ret = (1.0 + clean_ret).prod()
        num_years = len(clean_ret) / periods_per_year
        if num_years <= 0 or cum_ret <= 0:
            return 0.0
        return float(cum_ret ** (1.0 / num_years) - 1.0)

    @staticmethod
    def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
        """Annualized volatility."""
        clean_ret = returns.dropna()
        if len(clean_ret) < 2:
            return 0.0
        return float(clean_ret.std() * np.sqrt(periods_per_year))

    @staticmethod
    def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
        """Annualized Sharpe ratio."""
        clean_ret = returns.dropna()
        if len(clean_ret) < 2:
            return 0.0
        rf_daily = risk_free_rate / periods_per_year
        excess_returns = clean_ret - rf_daily
        vol = excess_returns.std()
        if vol == 0.0 or np.isnan(vol):
            return 0.0
        return float((excess_returns.mean() / vol) * np.sqrt(periods_per_year))

    @staticmethod
    def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
        """Annualized Sortino ratio (downside risk adjusted)."""
        clean_ret = returns.dropna()
        if len(clean_ret) < 2:
            return 0.0
        rf_daily = risk_free_rate / periods_per_year
        excess_returns = clean_ret - rf_daily
        downside_returns = excess_returns[excess_returns < 0]
        if len(downside_returns) < 1:
            return 0.0
        downside_vol = np.sqrt(np.mean(downside_returns ** 2)) * np.sqrt(periods_per_year)
        if downside_vol == 0.0 or np.isnan(downside_vol):
            return 0.0
        ann_ret = PerformanceMetrics.annualized_return(clean_ret, periods_per_year=periods_per_year)
        return float((ann_ret - risk_free_rate) / downside_vol)

    @staticmethod
    def max_drawdown_details(returns: pd.Series) -> tuple[float, int, pd.Series]:
        """
        Calculates Maximum Drawdown (as positive percentage loss), Max Drawdown Duration (days), and drawdown series.
        """
        clean_ret = returns.dropna()
        if len(clean_ret) == 0:
            return 0.0, 0, pd.Series()
        cum_wealth = (1.0 + clean_ret).cumprod()
        running_max = cum_wealth.cummax()
        drawdowns = (cum_wealth - running_max) / running_max
        max_dd = float(abs(drawdowns.min()))

        # Calculate max duration
        is_dd = drawdowns < 0
        durations = []
        current_dur = 0
        for val in is_dd:
            if val:
                current_dur += 1
            else:
                durations.append(current_dur)
                current_dur = 0
        durations.append(current_dur)
        max_dur = max(durations) if durations else 0

        return max_dd, max_dur, drawdowns

    @staticmethod
    def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
        """Calmar Ratio = Annualized Return / Max Drawdown."""
        ann_ret = PerformanceMetrics.annualized_return(returns, periods_per_year=periods_per_year)
        max_dd, _, _ = PerformanceMetrics.max_drawdown_details(returns)
        if max_dd == 0.0:
            return 0.0
        return float(ann_ret / max_dd)

    @staticmethod
    def hit_rate(returns: pd.Series) -> float:
        """Percentage of positive return days."""
        clean_ret = returns.dropna()
        if len(clean_ret) == 0:
            return 0.0
        return float((clean_ret > 0).sum() / len(clean_ret))

    @staticmethod
    def profit_factor(returns: pd.Series) -> float:
        """Profit Factor = Sum(Gains) / Sum(Losses)."""
        clean_ret = returns.dropna()
        gains = clean_ret[clean_ret > 0].sum()
        losses = abs(clean_ret[clean_ret < 0].sum())
        if losses == 0.0:
            return 0.0
        return float(gains / losses)

    @classmethod
    def compute_all(cls, returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> dict[str, float]:
        """Computes summary dictionary of all key performance metrics."""
        max_dd, max_dur, _ = cls.max_drawdown_details(returns)
        return {
            "cagr": cls.annualized_return(returns, periods_per_year=periods_per_year),
            "annualized_volatility": cls.annualized_volatility(returns, periods_per_year=periods_per_year),
            "sharpe_ratio": cls.sharpe_ratio(returns, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year),
            "sortino_ratio": cls.sortino_ratio(returns, risk_free_rate=risk_free_rate, periods_per_year=periods_per_year),
            "calmar_ratio": cls.calmar_ratio(returns, periods_per_year=periods_per_year),
            "max_drawdown": max_dd,
            "max_drawdown_duration": float(max_dur),
            "hit_rate": cls.hit_rate(returns),
            "profit_factor": cls.profit_factor(returns),
            "skewness": float(returns.dropna().skew()) if len(returns.dropna()) > 2 else 0.0,
            "kurtosis": float(returns.dropna().kurtosis()) if len(returns.dropna()) > 2 else 0.0,
        }
