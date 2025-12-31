from dataclasses import dataclass
from typing import Any, Optional
import pandas as pd

from ..statistics.performance import PerformanceMetrics
from ..risk.analytics import RiskAnalytics

@dataclass
class BacktestResult:
    """
    Encapsulates complete backtest execution outputs, time series, and summary performance metrics.
    """
    strategy_name: str
    factor_panel: pd.DataFrame
    executed_weights: pd.DataFrame
    gross_returns: pd.Series
    net_returns: pd.Series
    turnover: pd.Series
    transaction_costs: pd.Series
    benchmark_returns: Optional[pd.Series] = None
    config: Optional[dict[str, Any]] = None

    @property
    def metrics(self) -> dict[str, float]:
        """Computes comprehensive performance & risk metrics for net returns."""
        perf = PerformanceMetrics.compute_all(self.net_returns)
        risk = RiskAnalytics.compute_risk_summary(self.net_returns, self.executed_weights)
        
        # Add turnover statistics
        perf["avg_daily_turnover_pct"] = float(self.turnover.mean() * 100.0)
        perf["annualized_turnover_x"] = float(self.turnover.mean() * 252.0)
        perf["total_cost_bps"] = float(self.transaction_costs.sum() * 10000.0)

        perf.update(risk)
        return perf

    def summary_table(self) -> pd.DataFrame:
        """Returns metrics as formatted DataFrame table."""
        metrics_dict = self.metrics
        return pd.DataFrame(list(metrics_dict.items()), columns=["Metric", "Value"])
