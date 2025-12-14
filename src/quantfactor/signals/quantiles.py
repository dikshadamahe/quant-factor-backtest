import pandas as pd
import numpy as np

class QuantileAssigner:
    """
    Assigns cross-sectional factor values into N quantile buckets (1 to num_quantiles).
    1 = Lowest factor value bucket
    num_quantiles = Highest factor value bucket
    """

    @staticmethod
    def assign_quantiles(factor_panel: pd.DataFrame, num_quantiles: int = 5) -> pd.DataFrame:
        """
        Assigns quantiles cross-sectionally per row.
        Returns a DataFrame of integer quantile labels (1 to num_quantiles).
        """
        def _row_quantiles(row: pd.Series) -> pd.Series:
            valid_mask = row.notna()
            if valid_mask.sum() < num_quantiles:
                return pd.Series(np.nan, index=row.index)
            
            # Rank values and bin into quantiles
            ranks = row[valid_mask].rank(method="first")
            quantile_labels = pd.qcut(ranks, q=num_quantiles, labels=range(1, num_quantiles + 1))
            res = pd.Series(np.nan, index=row.index)
            res[valid_mask] = quantile_labels.astype(float)
            return res

        return factor_panel.apply(_row_quantiles, axis=1)
