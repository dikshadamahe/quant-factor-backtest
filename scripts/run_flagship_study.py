from pathlib import Path
import pandas as pd

from quantfactor.data.loader import DataLoader
from quantfactor.factors.registry import create_factor
from quantfactor.portfolio.construction import PortfolioBuilder
from quantfactor.execution.cost_model import TransactionCostModel
from quantfactor.backtest.engine import BacktestEngine
from quantfactor.statistics.hypothesis import HypothesisTesting
from quantfactor.statistics.multiple_testing import MultipleTestingCorrection
from quantfactor.validation.walk_forward import WalkForwardValidator
from quantfactor.validation.data_snooping import ExperimentRegistry
from quantfactor.diagnostics.factor_diagnostics import FactorDiagnostics
from quantfactor.diagnostics.regime import RegimeAnalysis
from quantfactor.reporting.plots import ResearchPlotter
from quantfactor.reporting.html_markdown import ResearchReportGenerator
from quantfactor.utils.logging import get_logger

logger = get_logger("flagship_study")

def main():
    logger.info("Starting Flagship Quantitative Factor Study...")

    # 1. Load Market Dataset
    market_data = DataLoader.generate_synthetic_market_data(num_assets=50, num_days=1260, seed=100)

    # 2. Define Factors & Strategies to compare
    strategies_def = [
        {
            "name": "Cross-Sectional Momentum (12M-1M Vol-Adj)",
            "factor_name": "cross_sectional_momentum",
            "factor_params": {"lookback_period": 252, "skip_period": 21, "volatility_adjusted": True},
            "rebal_freq": 21,
            "hypothesis": "Past 12M winners excluding 1M reversal continue to outperform when volatility-adjusted."
        },
        {
            "name": "Short-Term Price Reversal (5D)",
            "factor_name": "short_term_reversal",
            "factor_params": {"lookback_period": 5},
            "rebal_freq": 5,
            "hypothesis": "Past 5-day losers mean-revert over short holding horizons."
        },
        {
            "name": "Rolling Z-Score Reversion (20D)",
            "factor_name": "rolling_zscore_reversion",
            "factor_params": {"window": 20},
            "rebal_freq": 5,
            "hypothesis": "Assets deviating below 20-day mean revert to rolling moving average."
        }
    ]

    cost_model = TransactionCostModel(commission_bps=1.0, bid_ask_spread_bps=2.0, slippage_bps=5.0)

    results = []
    hypothesis_names = []
    raw_p_values = []
    exp_registry = ExperimentRegistry()

    for strat in strategies_def:
        logger.info(f"Running backtest for: {strat['name']}")
        factor = create_factor(strat["factor_name"], **strat["factor_params"])
        port_builder = PortfolioBuilder(
            weighting_scheme="equal", long_short=True, num_quantiles=5, rebalance_frequency=strat["rebal_freq"]
        )
        engine = BacktestEngine(factor=factor, portfolio_builder=port_builder, cost_model=cost_model, execution_lag=1)
        res = engine.run(market_data, strategy_name=strat["name"])
        results.append(res)

        # Hypothesis test on returns
        t_test_res = HypothesisTesting.return_t_test(res.net_returns)
        hypothesis_names.append(strat["name"])
        raw_p_values.append(t_test_res["p_value"])

        # Log to experiment registry
        exp_registry.log_experiment(
            factor_name=factor.name,
            hypothesis=strat["hypothesis"],
            params=strat["factor_params"],
            in_sample_range=(market_data.dates[0].strftime("%Y-%m-%d"), market_data.dates[504].strftime("%Y-%m-%d")),
            out_of_sample_range=(market_data.dates[505].strftime("%Y-%m-%d"), market_data.dates[-1].strftime("%Y-%m-%d")),
            raw_p_value=t_test_res["p_value"],
            sharpe_ratio=res.metrics["sharpe_ratio"],
        )

    # 3. Multiple Testing Correction Report
    logger.info("Applying Bonferroni and Benjamini-Hochberg FDR corrections...")
    multiple_testing_df = MultipleTestingCorrection.create_correction_report(hypothesis_names, raw_p_values, alpha=0.05)

    # 4. Walk-Forward Validation for Momentum strategy
    logger.info("Executing Walk-Forward Validation...")
    wf_validator = WalkForwardValidator(train_window=504, validation_window=126, test_window=126, step_size=126)

    def _eval_wf(data, params):
        f = create_factor("cross_sectional_momentum", **params)
        eng = BacktestEngine(factor=f, cost_model=cost_model)
        return eng.run(data).net_returns

    grid = [
        {"lookback_period": 126, "skip_period": 21, "volatility_adjusted": True},
        {"lookback_period": 252, "skip_period": 21, "volatility_adjusted": True},
        {"lookback_period": 252, "skip_period": 5, "volatility_adjusted": False},
    ]

    _, walk_forward_df, _ = wf_validator.run_walk_forward(market_data, _eval_wf, grid)

    # 5. Market Regime Analysis for top strategy (Momentum)
    logger.info("Analyzing Market Regimes...")
    top_result = results[0]
    regime_df = RegimeAnalysis.analyze_regime_performance(top_result.net_returns, market_data.benchmark)

    # 6. Generate Figures & Plots
    logger.info("Generating publication figures...")
    plotter = ResearchPlotter(output_dir="figures")
    fig_cum = plotter.plot_cumulative_returns(top_result, filename="momentum_vs_benchmark.png")
    fig_dd = plotter.plot_drawdown(top_result.net_returns, strategy_name=top_result.strategy_name, filename="momentum_drawdown.png")

    # Quantile returns & IC distribution for Momentum factor
    mom_factor_panel = top_result.factor_panel
    quantile_returns_df = FactorDiagnostics.compute_quantile_returns(mom_factor_panel, market_data.returns, num_quantiles=5)
    fig_quantiles = plotter.plot_quantile_returns(quantile_returns_df, filename="momentum_quantiles.png")

    ic_series = HypothesisTesting.compute_ic(mom_factor_panel, market_data.returns, method="spearman")
    fig_ic = plotter.plot_ic_distribution(ic_series, filename="momentum_ic.png")

    figures_dict = {
        "Cumulative Performance": fig_cum,
        "Portfolio Drawdown": fig_dd,
        "Factor Quantile Performance": fig_quantiles,
        "Information Coefficient (Rank IC)": fig_ic,
    }

    # 7. Generate & Save Research Report
    logger.info("Generating Markdown research report...")
    report_path = ResearchReportGenerator.save_report(
        output_filepath="reports/flagship_research_report.md",
        title="Cross-Sectional Momentum vs Short-Term Reversal",
        hypothesis="Evaluating factor persistent alpha, transaction cost sensitivity, multiple-testing significance, and walk-forward stability across market regimes.",
        results=results,
        multiple_testing_df=multiple_testing_df,
        walk_forward_df=walk_forward_df,
        regime_df=regime_df,
        figures_paths=figures_dict,
    )

    logger.info(f"Flagship Research Study successfully finished. Report saved to: {report_path.absolute()}")

if __name__ == "__main__":
    main()
