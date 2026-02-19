from pathlib import Path
from typing import Any, Union
import yaml

from .factors.registry import create_factor
from .portfolio.construction import PortfolioBuilder
from .execution.cost_model import TransactionCostModel
from .backtest.engine import BacktestEngine

class ExperimentConfig:
    """
    Parses and manages YAML experiment configurations for reproducible research runs.
    """

    def __init__(self, config_dict: dict[str, Any]):
        self.raw_config = config_dict

    @classmethod
    def from_yaml(cls, yaml_filepath: Union[str, Path]) -> "ExperimentConfig":
        with open(yaml_filepath, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(data)

    @property
    def strategy_name(self) -> str:
        return self.raw_config.get("strategy", {}).get("name", "UnnamedStrategy")

    def create_backtest_engine(self) -> BacktestEngine:
        factor, portfolio_builder, cost_model, execution_lag = self.create_components()
        return BacktestEngine(
            factor=factor,
            portfolio_builder=portfolio_builder,
            cost_model=cost_model,
            execution_lag=execution_lag,
        )

    def create_components(self) -> tuple[Any, PortfolioBuilder, TransactionCostModel, int]:
        strat_cfg = self.raw_config.get("strategy", {})
        factor_cfg = strat_cfg.get("factor", {})
        port_cfg = strat_cfg.get("portfolio", {})
        cost_cfg = strat_cfg.get("costs", {})
        exec_cfg = strat_cfg.get("execution", {})

        # Build factor
        factor_name = factor_cfg.get("name", "momentum")
        factor_params = factor_cfg.get("params", {})
        factor = create_factor(factor_name, **factor_params)

        # Build portfolio builder
        portfolio_builder = PortfolioBuilder(
            weighting_scheme=port_cfg.get("weighting", "equal"),
            long_short=port_cfg.get("long_short", True),
            num_quantiles=port_cfg.get("quantiles", 5),
            gross_exposure=port_cfg.get("gross_exposure", 1.0),
            max_position_size=port_cfg.get("max_position_size", 0.10),
            rebalance_frequency=port_cfg.get("rebalance_frequency", 1),
        )

        # Build transaction cost model
        cost_model = TransactionCostModel(
            commission_bps=cost_cfg.get("commission_bps", 1.0),
            bid_ask_spread_bps=cost_cfg.get("bid_ask_spread_bps", 2.0),
            slippage_bps=cost_cfg.get("slippage_bps", 5.0),
            impact_gamma=cost_cfg.get("impact_gamma", 0.0),
        )

        execution_lag = exec_cfg.get("execution_lag", 1)
        return factor, portfolio_builder, cost_model, execution_lag

    def create_backtest_engine(self) -> BacktestEngine:
        factor, portfolio_builder, cost_model, execution_lag = self.create_components()
        return BacktestEngine(
            factor=factor,
            portfolio_builder=portfolio_builder,
            cost_model=cost_model,
            execution_lag=execution_lag,
        )
