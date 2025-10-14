from dataclasses import dataclass
from typing import Optional
import pandas as pd

@dataclass
class MarketDataContainer:
    """
    Standardized container for cross-sectional market data.
    Prices and volume data are stored as wide pandas DataFrames where:
    - Index: DatetimeIndex (sorted ascending)
    - Columns: Asset symbols (str)
    """
    close: pd.DataFrame
    open: Optional[pd.DataFrame] = None
    high: Optional[pd.DataFrame] = None
    low: Optional[pd.DataFrame] = None
    volume: Optional[pd.DataFrame] = None
    benchmark: Optional[pd.Series] = None

    def __post_init__(self):
        self._validate()

    def _validate(self):
        if not isinstance(self.close.index, pd.DatetimeIndex):
            raise ValueError("close DataFrame index must be a pandas DatetimeIndex.")
        if not self.close.index.is_monotonic_increasing:
            raise ValueError("close DataFrame index must be sorted in ascending chronological order.")
        if self.close.index.has_duplicates:
            raise ValueError("close DataFrame index contains duplicate timestamps.")

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def returns(self) -> pd.DataFrame:
        """Percentage price changes (close-to-close)."""
        return self.close.pct_change(fill_method=None)
