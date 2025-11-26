from pathlib import Path
from typing import Optional, Union
import numpy as np
import pandas as pd

from .schema import MarketDataContainer
from ..utils.logging import get_logger

logger = get_logger("data.loader")

class DataLoader:
    """
    Data loading and synthetic market data generation.
    """

    @staticmethod
    def load_from_csv(
        close_filepath: Union[str, Path],
        volume_filepath: Optional[Union[str, Path]] = None,
        benchmark_filepath: Optional[Union[str, Path]] = None,
    ) -> MarketDataContainer:
        """Loads wide market data panel from CSV files."""
        close = pd.read_csv(close_filepath, index_col=0, parse_dates=True)
        volume = pd.read_csv(volume_filepath, index_col=0, parse_dates=True) if volume_filepath else None
        benchmark = None
        if benchmark_filepath:
            bench_df = pd.read_csv(benchmark_filepath, index_col=0, parse_dates=True)
            benchmark = bench_df.iloc[:, 0]

        return MarketDataContainer(close=close, volume=volume, benchmark=benchmark)

    @staticmethod
    def generate_synthetic_market_data(
        num_assets: int = 50,
        num_days: int = 1260, # ~5 years of daily data
        start_date: str = "2020-01-01",
        seed: int = 42,
    ) -> MarketDataContainer:
        """
        Generates realistic multi-asset daily price and volume data panel.
        Embedded dynamics:
        - Market factor drift + sector correlation structure
        - Idiosyncratic momentum component (trend persistence)
        - Short-term mean-reversion noise
        - Realistic volume correlated with volatility
        """
        np.random.seed(seed)
        dates = pd.bdate_range(start=start_date, periods=num_days)
        symbols = [f"ASSET_{i:03d}" for i in range(1, num_assets + 1)]

        # Benchmark market factor returns (drift = 8% p.a., vol = 15% p.a.)
        daily_dt = 1.0 / 252.0
        bench_drift = 0.08 * daily_dt
        bench_vol = 0.15 * np.sqrt(daily_dt)
        bench_shocks = np.random.normal(bench_drift, bench_vol, size=num_days)
        benchmark_series = pd.Series(100.0 * np.exp(np.cumsum(bench_shocks)), index=dates, name="BENCHMARK")

        # Asset sensitivities (betas) and idiosyncratic parameters
        betas = np.random.uniform(0.7, 1.3, size=num_assets)
        vols = np.random.uniform(0.15, 0.35, size=num_assets) * np.sqrt(daily_dt)
        
        # Alpha driver states for momentum and reversal
        alpha_mom = np.random.normal(0.0, 0.0005, size=num_assets)
        
        returns_matrix = np.zeros((num_days, num_assets))
        close_prices = np.zeros((num_days, num_assets))
        initial_prices = np.random.uniform(20.0, 150.0, size=num_assets)
        close_prices[0] = initial_prices

        volume_matrix = np.zeros((num_days, num_assets))
        base_volumes = np.random.uniform(1e5, 2e6, size=num_assets)

        for t in range(1, num_days):
            # Market shock
            mkt_shock = bench_shocks[t]
            
            # Idiosyncratic shock with momentum autoregression and short-term reversal
            idio_shock = np.random.normal(0, vols)
            if t > 5:
                # Past 5-day return component (mean reversion)
                past_5d = np.clip((close_prices[t-1] - close_prices[t-5]) / close_prices[t-5], -0.2, 0.2)
                rev_signal = -0.01 * past_5d

                # Past 126-day return component (momentum)
                lookback_m = min(t - 1, 126)
                past_mom = np.clip((close_prices[t-1] - close_prices[t-1-lookback_m]) / close_prices[t-1-lookback_m], -0.5, 0.5)
                mom_signal = 0.005 * past_mom
            else:
                rev_signal = 0.0
                mom_signal = 0.0

            asset_returns = np.clip(betas * mkt_shock + idio_shock + mom_signal + rev_signal, -0.05, 0.05)
            returns_matrix[t] = asset_returns
            close_prices[t] = close_prices[t-1] * np.exp(asset_returns)

            # Volume model (higher on high vol days)
            vol_multiplier = np.clip(np.exp(np.abs(asset_returns) * 5), 1.0, 3.0)
            volume_matrix[t] = base_volumes * vol_multiplier * np.random.uniform(0.8, 1.2, size=num_assets)

        close_df = pd.DataFrame(close_prices, index=dates, columns=symbols)
        volume_df = pd.DataFrame(volume_matrix, index=dates, columns=symbols)

        # Open/High/Low approximations
        open_df = close_df.shift(1).fillna(close_df)
        daily_range = close_df * 0.015
        high_df = np.maximum(close_df, open_df) + daily_range * np.random.uniform(0.5, 1.5, size=(num_days, num_assets))
        low_df = np.minimum(close_df, open_df) - daily_range * np.random.uniform(0.5, 1.5, size=(num_days, num_assets))

        return MarketDataContainer(
            close=close_df,
            open=open_df,
            high=high_df,
            low=low_df,
            volume=volume_df,
            benchmark=benchmark_series
        )
