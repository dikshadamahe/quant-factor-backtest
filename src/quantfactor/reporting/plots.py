from pathlib import Path
from typing import Optional, Union
import matplotlib
matplotlib.use("Agg") # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from ..backtest.results import BacktestResult

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

class ResearchPlotter:
    """
    Generates publication-quality charts and figures for research reports.
    """

    def __init__(self, output_dir: Union[str, Path] = "figures"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_cumulative_returns(
        self,
        result: BacktestResult,
        filename: str = "cumulative_returns.png"
    ) -> Path:
        """Plots Gross vs Net strategy returns alongside benchmark."""
        fig, ax = plt.subplots(figsize=(10, 5), dpi=300)

        cum_gross = (1.0 + pd.to_numeric(result.gross_returns, errors="coerce").fillna(0.0)).cumprod()
        cum_net = (1.0 + pd.to_numeric(result.net_returns, errors="coerce").fillna(0.0)).cumprod()

        ax.plot(cum_gross.index, cum_gross.to_numpy(dtype=float), label="Gross Strategy Return", color="#2b5c8f", linewidth=1.8)
        ax.plot(cum_net.index, cum_net.to_numpy(dtype=float), label="Net Strategy Return (After Costs)", color="#d95f02", linewidth=2.0)

        if result.benchmark_returns is not None:
            cum_bench = (1.0 + pd.to_numeric(result.benchmark_returns, errors="coerce").fillna(0.0)).cumprod()
            ax.plot(cum_bench.index, cum_bench.to_numpy(dtype=float), label="Benchmark", color="#7570b3", linestyle="--", alpha=0.8)

        ax.set_title(f"Cumulative Performance — {result.strategy_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Growth of $1.00")
        ax.legend(loc="upper left")
        fig.tight_layout()

        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=300)
        plt.close(fig)
        return filepath

    def plot_drawdown(
        self,
        returns: pd.Series,
        strategy_name: str = "Strategy",
        filename: str = "drawdown.png"
    ) -> Path:
        """Plots drawdown time series chart."""
        fig, ax = plt.subplots(figsize=(10, 4), dpi=300)

        clean_ret = pd.to_numeric(returns, errors="coerce").fillna(0.0)
        cum_wealth = (1.0 + clean_ret).cumprod()
        running_max = cum_wealth.cummax()
        drawdown = (cum_wealth - running_max) / running_max

        dd_vals = drawdown.to_numpy(dtype=float) * 100.0

        ax.fill_between(drawdown.index, dd_vals, 0, color="#cb181d", alpha=0.4)
        ax.plot(drawdown.index, dd_vals, color="#a50f15", linewidth=1.0)

        ax.set_title(f"Portfolio Drawdown (%) — {strategy_name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Drawdown (%)")
        fig.tight_layout()

        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=300)
        plt.close(fig)
        return filepath

    def plot_quantile_returns(
        self,
        quantile_returns: pd.DataFrame,
        filename: str = "quantile_returns.png"
    ) -> Path:
        """Plots annual returns across factor quantiles."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

        # Bar chart of mean annualized returns per quantile
        q_cols = [c for c in quantile_returns.columns if c.startswith("Q")]
        q_clean = quantile_returns[q_cols].apply(pd.to_numeric, errors="coerce")
        mean_ann = (1.0 + q_clean.mean()) ** 252 - 1.0

        sns.barplot(x=list(mean_ann.index), y=mean_ann.to_numpy(dtype=float) * 100.0, ax=ax1, palette="Blues_d")
        ax1.set_title("Mean Annualized Return by Quantile (%)", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Annualized Return (%)")

        # Cumulative quantile growth
        for q_col in q_cols:
            cum_q = (1.0 + q_clean[q_col].fillna(0.0)).cumprod()
            ax2.plot(cum_q.index, cum_q.to_numpy(dtype=float), label=q_col)

        ax2.set_title("Cumulative Growth by Quantile", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Growth of $1.00")
        ax2.legend(loc="upper left")

        fig.tight_layout()
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=300)
        plt.close(fig)
        return filepath

    def plot_ic_distribution(
        self,
        ic_series: pd.Series,
        filename: str = "ic_distribution.png"
    ) -> Path:
        """Plots Information Coefficient (Rank IC) time series and distribution histogram."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), dpi=300)

        clean_ic = pd.to_numeric(ic_series, errors="coerce").dropna()
        rolling_ic = clean_ic.rolling(window=60, min_periods=20).mean()

        ax1.plot(clean_ic.index, clean_ic.to_numpy(dtype=float), color="#999999", alpha=0.3, label="Daily Rank IC")
        ax1.plot(rolling_ic.index, rolling_ic.to_numpy(dtype=float), color="#1b9e77", linewidth=2.0, label="60d Rolling Rank IC")
        ax1.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax1.set_title("Information Coefficient (Rank IC) Over Time", fontsize=11, fontweight="bold")
        ax1.legend(loc="upper left")

        sns.histplot(clean_ic.to_numpy(dtype=float), kde=True, ax=ax2, color="#1b9e77", bins=30)
        mean_val = float(clean_ic.mean())
        ax2.axvline(mean_val, color="red", linestyle="--", label=f"Mean IC = {mean_val:.4f}")
        ax2.set_title("Rank IC Distribution", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Rank IC")
        ax2.legend()

        fig.tight_layout()
        filepath = self.output_dir / filename
        fig.savefig(filepath, dpi=300)
        plt.close(fig)
        return filepath
