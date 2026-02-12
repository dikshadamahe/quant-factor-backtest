from pathlib import Path
from typing import Optional, Union
import pandas as pd

from ..backtest.results import BacktestResult

class ResearchReportGenerator:
    """
    Generates quantitative factor research reports in Markdown and HTML.
    """

    @staticmethod
    def generate_markdown_report(
        title: str,
        hypothesis: str,
        results: list[BacktestResult],
        multiple_testing_df: Optional[pd.DataFrame] = None,
        walk_forward_df: Optional[pd.DataFrame] = None,
        regime_df: Optional[pd.DataFrame] = None,
        figures_paths: Optional[dict[str, Path]] = None,
    ) -> str:
        """
        Builds Markdown research report.
        """
        lines = [
            f"# Flagship Quantitative Factor Research Study",
            f"## {title}",
            "",
            f"### Research Hypothesis",
            f"> {hypothesis}",
            "",
            "## Strategy Performance Comparison",
            "",
        ]

        # Table of main strategy comparison
        records = []
        for res in results:
            m = res.metrics
            records.append({
                "Strategy": res.strategy_name,
                "CAGR (%)": f"{m['cagr']*100:.2f}%",
                "Vol (%)": f"{m['annualized_volatility']*100:.2f}%",
                "Sharpe": f"{m['sharpe_ratio']:.2f}",
                "Sortino": f"{m['sortino_ratio']:.2f}",
                "Calmar": f"{m['calmar_ratio']:.2f}",
                "Max DD (%)": f"{m['max_drawdown']*100:.2f}%",
                "Hit Rate (%)": f"{m['hit_rate']*100:.2f}%",
                "Ann. Turnover (x)": f"{m['annualized_turnover_x']:.2f}x",
                "Total Costs (bps)": f"{m['total_cost_bps']:.1f}",
            })

        comp_df = pd.DataFrame(records)
        lines.append(comp_df.to_markdown(index=False))
        lines.append("")

        if multiple_testing_df is not None and not multiple_testing_df.empty:
            lines.append("## Statistical Hypothesis & Multiple Testing Corrections")
            lines.append("Multiple testing corrections prevent data-snooping and false discovery (p-hacking).")
            lines.append("")
            lines.append(multiple_testing_df.to_markdown(index=False))
            lines.append("")

        if walk_forward_df is not None and not walk_forward_df.empty:
            lines.append("## Walk-Forward Out-Of-Sample Validation")
            lines.append("Out-of-sample window validation performance to evaluate parameter stability and over-fitting.")
            lines.append("")
            lines.append(walk_forward_df.to_markdown(index=False))
            lines.append("")

        if regime_df is not None and not regime_df.empty:
            lines.append("## Market Regime Decomposition")
            lines.append("Performance evaluated across trend (Bull/Bear) and volatility (High/Low Vol) regimes.")
            lines.append("")
            lines.append(regime_df.to_markdown(index=False))
            lines.append("")

        if figures_paths:
            lines.append("## Visual Diagnostics")
            for fig_name, fig_path in figures_paths.items():
                rel_path = fig_path.name
                lines.append(f"### {fig_name}")
                lines.append(f"![{fig_name}]({rel_path})")
                lines.append("")

        lines.append("## Research Conclusion & Methodology Limitations")
        lines.append("- **Point-in-Time Correctness**: Execution lag enforced strictly (t+1 execution on signals computed at date t).")
        lines.append("- **Transaction Costs**: Explicitly modeled fixed commission, bid/ask spread proxy, and turnover-based slippage.")
        lines.append("- **Limitations**: Data relies on available daily market panel; corporate actions or unmodeled intraday market impact could affect actual execution.")
        lines.append("")

        return "\n".join(lines)

    @classmethod
    def save_report(
        cls,
        output_filepath: Union[str, Path],
        title: str,
        hypothesis: str,
        results: list[BacktestResult],
        multiple_testing_df: Optional[pd.DataFrame] = None,
        walk_forward_df: Optional[pd.DataFrame] = None,
        regime_df: Optional[pd.DataFrame] = None,
        figures_paths: Optional[dict[str, Path]] = None,
    ) -> Path:
        filepath = Path(output_filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        content = cls.generate_markdown_report(
            title=title,
            hypothesis=hypothesis,
            results=results,
            multiple_testing_df=multiple_testing_df,
            walk_forward_df=walk_forward_df,
            regime_df=regime_df,
            figures_paths=figures_paths,
        )
        filepath.write_text(content, encoding="utf-8")
        return filepath
