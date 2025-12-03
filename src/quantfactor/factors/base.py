from abc import ABC, abstractmethod
from typing import Any, Optional
import pandas as pd

from ..data.schema import MarketDataContainer
from .transforms import FactorTransforms

class Factor(ABC):
    """
    Abstract Base Class for quantitative factors.
    """

    def __init__(
        self,
        name: str,
        winsorize_bounds: Optional[tuple[float, float]] = (0.01, 0.99),
        zscore_transform: bool = True,
        rank_transform: bool = False,
        **kwargs: Any
    ):
        self.name = name
        self.winsorize_bounds = winsorize_bounds
        self.zscore_transform = zscore_transform
        self.rank_transform = rank_transform
        self.params = kwargs

    @abstractmethod
    def _compute_raw(self, data: MarketDataContainer) -> pd.DataFrame:
        """
        Calculates raw factor values.
        Must return a wide pandas DataFrame (index=date, columns=symbols).
        """
        pass

    def compute(self, data: MarketDataContainer) -> pd.DataFrame:
        """
        Computes raw factor values and applies configured post-processing transformations
        (winsorization, z-scoring, ranking).
        """
        factor_df = self._compute_raw(data)

        if self.winsorize_bounds is not None:
            lower, upper = self.winsorize_bounds
            factor_df = FactorTransforms.winsorize(factor_df, lower_quantile=lower, upper_quantile=upper)

        if self.rank_transform:
            factor_df = FactorTransforms.rank(factor_df)
        elif self.zscore_transform:
            factor_df = FactorTransforms.zscore(factor_df)

        return factor_df
