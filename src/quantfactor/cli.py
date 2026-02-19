from pathlib import Path
import click
import pandas as pd
import json

from .data.loader import DataLoader
from .data.validation import DataValidator
from .data.point_in_time import PointInTimeAligner
from .factors.registry import create_factor
from .config import ExperimentConfig
from .backtest.engine import BacktestEngine
from .diagnostics.factor_diagnostics import FactorDiagnostics
from .diagnostics.regime import RegimeAnalysis
from .statistics.hypothesis import HypothesisTesting
from .statistics.multiple_testing import MultipleTestingCorrection
from .validation.walk_forward import WalkForwardValidator
from .validation.leakage_test import LookaheadLeakageTester
from .reporting.plots import ResearchPlotter
from .reporting.html_markdown import ResearchReportGenerator
from .utils.logging import get_logger

logger = get_logger("cli")

@click.group()
def main():
    """QuantFactor — Quantitative Factor Research & Backtesting Platform CLI."""
    pass

@main.command()
@click.option("--data-dir", default="data", help="Path to data directory.")
@click.option("--num-assets", default=50, help="Number of assets to generate if data missing.")
@click.option("--num-days", default=1260, help="Number of trading days.")
def validate_data(data_dir: str, num_assets: int, num_days: int):
    """Validates data schema, timestamp ordering, and missingness."""
    logger.info("Validating market dataset...")
    data_path = Path(data_dir) / "sample_prices.csv"

    if data_path.exists():
        market_data = DataLoader.load_from_csv(data_path)
    else:
        logger.info("Sample CSV not found. Generating synthetic market dataset...")
        market_data = DataLoader.generate_synthetic_market_data(num_assets=num_assets, num_days=num_days)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        market_data.close.to_csv(data_path)

    validator = DataValidator()
    cleaned = validator.clean_and_validate(market_data)

    click.echo("Data Validation Status: PASSED")
    click.echo(f"Total Trading Days: {len(cleaned.dates)}")
    click.echo(f"Total Universe Assets: {len(cleaned.symbols)}")
    click.echo(f"Date Range: {cleaned.dates[0].strftime('%Y-%m-%d')} to {cleaned.dates[-1].strftime('%Y-%m-%d')}")

@main.command()
@click.option("--factor-name", default="momentum", help="Name of factor to compute.")
@click.option("--config-path", default=None, help="Path to YAML experiment config.")
@click.option("--output-dir", default="data", help="Output directory to save factor panel.")
def build_factors(factor_name: str, config_path: str, output_dir: str):
    """Computes factor panel across asset universe."""
    logger.info(f"Computing factor '{factor_name}'...")
    market_data = DataLoader.generate_synthetic_market_data()

    if config_path:
        cfg = ExperimentConfig.from_yaml(config_path)
        factor, _, _, _ = cfg.create_components()
    else:
        factor = create_factor(factor_name)

    factor_panel = factor.compute(market_data)

    out_path = Path(output_dir) / f"{factor_name}_panel.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    factor_panel.to_csv(out_path)
    click.echo(f"Successfully computed factor panel and saved to: {out_path}")

@main.command()
@click.option("--config", required=True, help="Path to YAML experiment config file.")
def run_backtest(config: str):
    """Runs strategy backtest using YAML experiment configuration."""
    logger.info(f"Loading experiment config: {config}")
    cfg = ExperimentConfig.from_yaml(config)
    engine = cfg.create_backtest_engine()

    market_data = DataLoader.generate_synthetic_market_data()
    result = engine.run(market_data, strategy_name=cfg.strategy_name)

    click.echo(f"=== Backtest Results: {result.strategy_name} ===")
    click.echo(result.summary_table().to_string(index=False))

@main.command()
@click.option("--config", required=True, help="Path to YAML experiment config file.")
def run_validation(config: str):
    """Runs Walk-Forward Out-of-Sample validation."""
    logger.info(f"Executing Walk-Forward validation for: {config}")
    cfg = ExperimentConfig.from_yaml(config)

    market_data = DataLoader.generate_synthetic_market_data(num_days=1260)
    
    validator = WalkForwardValidator(train_window=504, validation_window=126, test_window=126, step_size=126)

    def _eval_fn(data, params):
        factor = create_factor("momentum", **params)
        engine = BacktestEngine(factor=factor)
        res = engine.run(data)
        return res.net_returns

    grid = [
        {"lookback_period": 126, "skip_period": 21},
        {"lookback_period": 252, "skip_period": 21},
        {"lookback_period": 252, "skip_period": 5},
    ]

    oos_ret, summary_df, _ = validator.run_walk_forward(market_data, _eval_fn, grid)

    click.echo("=== Walk-Forward Out-Of-Sample Summary ===")
    click.echo(summary_df.to_string(index=False))

@main.command()
@click.option("--factor-name", default="momentum", help="Name of factor to analyze.")
def analyze_factor(factor_name: str):
    """Calculates Rank IC, IC decay, quantile returns, and factor autocorrelation."""
    logger.info(f"Analyzing factor '{factor_name}'...")
    market_data = DataLoader.generate_synthetic_market_data()
    factor = create_factor(factor_name)
    factor_panel = factor.compute(market_data)

    ic_series = HypothesisTesting.compute_ic(factor_panel, market_data.returns, method="spearman")
    ic_stats = HypothesisTesting.ic_statistics(ic_series)
    autocorr = FactorDiagnostics.compute_factor_autocorrelation(factor_panel, lag=1)

    click.echo(f"=== Factor Diagnostics: {factor.name} ===")
    click.echo(f"Mean Rank IC: {ic_stats['mean_ic']:.4f}")
    click.echo(f"Rank IC t-statistic: {ic_stats['t_stat']:.2f} (p-value: {ic_stats['p_value']:.4f})")
    click.echo(f"Rank IC IR (Annualized): {ic_stats['ic_ir']:.2f}")
    click.echo(f"Factor 1-Day Rank Autocorrelation: {autocorr:.4f}")

@main.command()
def generate_report():
    """Runs Flagship Research Study comparing Momentum vs Mean Reversion and generates complete report."""
    from scripts.run_flagship_study import main as run_flagship
    logger.info("Executing Flagship Quantitative Research Study...")
    run_flagship()
    click.echo("Flagship study complete. Report saved to reports/flagship_research_report.md")

if __name__ == "__main__":
    main()
