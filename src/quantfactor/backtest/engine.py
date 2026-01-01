import pandas as pd
from typing import Optional, Any

from ..data.schema import MarketDataContainer
from ..data.validation import DataValidator
from ..factors.base import Factor
from ..portfolio.construction import PortfolioBuilder
from ..execution.cost_model import TransactionCostModel
from ..execution.engine import ExecutionEngine
from .results import BacktestResult
from ..utils.logging import get_logger

logger = get_logger("backtest.engine")

class BacktestEngine:
    """
    Core Backtest Pipeline Coordinator.

    Pipeline:
    Market Data -> Clean Data -> Compute Factor (t) -> Portfolio Weights (t) -> Execution Engine (t + lag) -> Results
    """

    def __init__(
        self,
        factor: Factor,
        portfolio_builder: Optional[PortfolioBuilder] = None,
        cost_model: Optional[TransactionCostModel] = None,
        execution_lag: int = 1,
    ):
        self.factor = factor
        self.portfolio_builder = portfolio_builder or PortfolioBuilder()
        self.cost_model = cost_model or TransactionCostModel()
        self.execution_lag = execution_lag
        self.execution_engine = ExecutionEngine(cost_model=self.cost_model)

    def run(self, market_data: MarketDataContainer, strategy_name: Optional[str] = None) -> BacktestResult:
        """
        Executes end-to-end backtest on provided market data container.
        """
        strat_name = strategy_name or self.factor.name

        # Clean market data
        validator = DataValidator()
        clean_data = validator.clean_and_validate(market_data)

        # 1. Compute Factor Panel (Information known up to date t)
        logger.info(f"Computing factor '{self.factor.name}'...")
        factor_panel = self.factor.compute(clean_data)

        # 2. Build Target Portfolio Weights (Target established at date t)
        logger.info("Constructing portfolio weights...")
        target_weights = self.portfolio_builder.build_weights(factor_panel, prices=clean_data.close)

        # 3. Simulate Execution & Realized Returns (Executed at t + execution_lag)
        logger.info(f"Simulating trade execution with lag={self.execution_lag}...")
        gross_ret, net_ret, turnover, costs, exec_weights = self.execution_engine.execute_portfolio(
            target_weights, clean_data, execution_lag=self.execution_lag
        )

        bench_ret = clean_data.benchmark.pct_change(fill_method=None) if clean_data.benchmark is not None else None

        return BacktestResult(
            strategy_name=strat_name,
            factor_panel=factor_panel,
            executed_weights=exec_weights,
            gross_returns=gross_ret,
            net_returns=net_ret,
            turnover=turnover,
            transaction_costs=costs,
            benchmark_returns=bench_ret,
            config={
                "factor_name": self.factor.name,
                "execution_lag": self.execution_lag,
                "weighting_scheme": self.portfolio_builder.weighting_scheme,
                "long_short": self.portfolio_builder.long_short,
            }
        )
