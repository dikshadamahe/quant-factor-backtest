import pandas as pd
import numpy as np
from .schema import MarketDataContainer
from ..utils.logging import get_logger

logger = get_logger("data.validation")

class DataValidator:
    """
    Cleans, validates, and ensures data integrity of MarketDataContainer.
    """

    def __init__(self, min_history_pct: float = 0.5, max_missing_consecutive: int = 10):
        self.min_history_pct = min_history_pct
        self.max_missing_consecutive = max_missing_consecutive

    def clean_and_validate(self, container: MarketDataContainer) -> MarketDataContainer:
        """
        Cleans market data by enforcing index sorting, filling isolated missing values,
        and filtering out assets with insufficient historical data.
        """
        close = container.close.copy()

        # Sort index
        close = close.sort_index()

        # Remove duplicate timestamps
        if close.index.has_duplicates:
            logger.warning("Duplicate timestamps found. Keeping first occurrences.")
            close = close[~close.index.duplicated(keep="first")]

        # Filter out assets with too many missing values
        valid_counts = close.notna().sum(axis=0)
        min_required = int(len(close) * self.min_history_pct)
        valid_symbols = valid_counts[valid_counts >= min_required].index.tolist()

        if len(valid_symbols) < len(close.columns):
            dropped = set(close.columns) - set(valid_symbols)
            logger.info(f"Dropped {len(dropped)} symbols due to insufficient history: {dropped}")

        close = close[valid_symbols]

        # Forward fill missing prices up to max limit (never backfill past inception)
        close = close.ffill(limit=self.max_missing_consecutive)

        # Re-construct cleaned container
        open_df = container.open[valid_symbols].sort_index().ffill(limit=self.max_missing_consecutive) if container.open is not None else None
        high_df = container.high[valid_symbols].sort_index().ffill(limit=self.max_missing_consecutive) if container.high is not None else None
        low_df = container.low[valid_symbols].sort_index().ffill(limit=self.max_missing_consecutive) if container.low is not None else None
        volume_df = container.volume[valid_symbols].sort_index().fillna(0.0) if container.volume is not None else None

        return MarketDataContainer(
            close=close,
            open=open_df,
            high=high_df,
            low=low_df,
            volume=volume_df,
            benchmark=container.benchmark,
        )
