import pandas as pd
import numpy as np
from typing import Callable, Any

from ..data.schema import MarketDataContainer
from ..statistics.performance import PerformanceMetrics
from ..utils.logging import get_logger

logger = get_logger("validation.walk_forward")

class WalkForwardValidator:
    """
    Walk-Forward Validation Engine.

    Structure:
    Split historical timeline into sequential windows:
    [ TRAIN_WINDOW ] -> [ VALIDATION_WINDOW ] -> [ TEST_WINDOW (Out-of-Sample) ]
    Roll window forward by step_size periods.
    """

    def __init__(
        self,
        train_window: int = 756,      # ~3 years
        validation_window: int = 126, # ~6 months
        test_window: int = 126,       # ~6 months
        step_size: int = 126,         # ~6 months step
        expanding_train: bool = False,
    ):
        self.train_window = train_window
        self.validation_window = validation_window
        self.test_window = test_window
        self.step_size = step_size
        self.expanding_train = expanding_train

    def run_walk_forward(
        self,
        market_data: MarketDataContainer,
        run_backtest_fn: Callable[[MarketDataContainer, dict[str, Any]], pd.Series],
        param_grid: list[dict[str, Any]],
    ) -> tuple[pd.Series, pd.DataFrame, list[dict[str, Any]]]:
        """
        Executes Walk-Forward optimization and out-of-sample backtesting.

        Args:
            market_data: MarketDataContainer.
            run_backtest_fn: Function accepting (subset_market_data, params) returning net daily returns series.
            param_grid: List of parameter dictionaries to evaluate during validation stage.

        Returns:
            oos_returns: Combined Out-Of-Sample daily return series concatenated across test windows.
            window_summary_df: Performance breakdown per walk-forward window.
            selected_params_history: History of optimal parameters selected per window.
        """
        dates = market_data.dates
        total_len = len(dates)
        min_required = self.train_window + self.validation_window + self.test_window

        if total_len < min_required:
            raise ValueError(
                f"Data length ({total_len}) insufficient for Walk-Forward settings. Required at least {min_required} days."
            )

        start_idx = 0
        window_records = []
        oos_returns_list = []
        selected_params_history = []

        window_id = 1
        while start_idx + self.train_window + self.validation_window + self.test_window <= total_len:
            train_end = start_idx + self.train_window
            val_end = train_end + self.validation_window
            test_end = val_end + self.test_window

            train_dates = dates[:train_end] if self.expanding_train else dates[start_idx:train_end]
            val_dates = dates[train_end:val_end]
            test_dates = dates[val_end:test_end]

            logger.info(
                f"Walk-Forward Window {window_id}: Train [{train_dates[0].strftime('%Y-%m-%d')} to {train_dates[-1].strftime('%Y-%m-%d')}], "
                f"Val [{val_dates[0].strftime('%Y-%m-%d')} to {val_dates[-1].strftime('%Y-%m-%d')}], "
                f"Test OOS [{test_dates[0].strftime('%Y-%m-%d')} to {test_dates[-1].strftime('%Y-%m-%d')}]"
            )

            # Slice market data for Validation stage
            val_data = self._slice_market_data(market_data, val_dates)

            # Grid search on Validation window
            best_sharpe = -999.0
            best_params = param_grid[0]
            for params in param_grid:
                val_returns = run_backtest_fn(val_data, params)
                sharpe = PerformanceMetrics.sharpe_ratio(val_returns)
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_params = params

            selected_params_history.append({"window_id": window_id, "params": best_params, "val_sharpe": best_sharpe})

            # Evaluate selected parameters on OOS Test window strictly
            test_data = self._slice_market_data(market_data, test_dates)
            test_returns = run_backtest_fn(test_data, best_params)

            oos_returns_list.append(test_returns)

            # Record metrics
            test_sharpe = PerformanceMetrics.sharpe_ratio(test_returns)
            test_cagr = PerformanceMetrics.annualized_return(test_returns)
            test_vol = PerformanceMetrics.annualized_volatility(test_returns)
            test_dd, _, _ = PerformanceMetrics.max_drawdown_details(test_returns)

            window_records.append({
                "window_id": window_id,
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "val_start": val_dates[0],
                "val_end": val_dates[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
                "selected_params": str(best_params),
                "val_sharpe": float(best_sharpe),
                "oos_cagr": float(test_cagr),
                "oos_volatility": float(test_vol),
                "oos_sharpe": float(test_sharpe),
                "oos_max_drawdown": float(test_dd),
            })

            start_idx += self.step_size
            window_id += 1

        combined_oos_returns = pd.concat(oos_returns_list).sort_index()
        # Remove any date duplicates from boundary overlaps
        combined_oos_returns = combined_oos_returns[~combined_oos_returns.index.duplicated(keep="first")]

        summary_df = pd.DataFrame(window_records)
        return combined_oos_returns, summary_df, selected_params_history

    def _slice_market_data(self, data: MarketDataContainer, slice_dates: pd.DatetimeIndex) -> MarketDataContainer:
        """Slices MarketDataContainer to specified date range."""
        close = data.close.loc[slice_dates]
        open_df = data.open.loc[slice_dates] if data.open is not None else None
        high_df = data.high.loc[slice_dates] if data.high is not None else None
        low_df = data.low.loc[slice_dates] if data.low is not None else None
        volume_df = data.volume.loc[slice_dates] if data.volume is not None else None
        bench = data.benchmark.loc[slice_dates] if data.benchmark is not None else None

        return MarketDataContainer(
            close=close, open=open_df, high=high_df, low=low_df, volume=volume_df, benchmark=bench
        )
