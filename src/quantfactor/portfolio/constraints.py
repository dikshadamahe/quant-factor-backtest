import pandas as pd
import numpy as np

class PortfolioConstraints:
    """
    Applies constraints to raw portfolio weights cross-sectionally:
    - Gross exposure normalization (e.g. sum(|w|) = gross_exposure)
    - Net exposure constraint (e.g. sum(w) = net_exposure for long-short)
    - Max position weight clipping
    """

    @staticmethod
    def normalize_weights(
        raw_weights: pd.DataFrame,
        gross_exposure: float = 1.0,
        long_short: bool = True
    ) -> pd.DataFrame:
        """
        Normalizes weights per date:
        If long_short:
          Sum of positive weights = gross_exposure / 2
          Sum of negative weights = -gross_exposure / 2
          Total gross exposure = gross_exposure, Total net exposure = 0.0
        If long_only:
          Sum of positive weights = gross_exposure
        """
        weights = raw_weights.copy()

        def _normalize_row(row: pd.Series) -> pd.Series:
            pos_mask = row > 0
            neg_mask = row < 0

            pos_sum = row[pos_mask].sum()
            neg_sum = abs(row[neg_mask].sum())

            res = pd.Series(0.0, index=row.index)

            if long_short:
                target_leg = gross_exposure / 2.0
                if pos_sum > 0:
                    res[pos_mask] = row[pos_mask] * (target_leg / pos_sum)
                if neg_sum > 0:
                    res[neg_mask] = row[neg_mask] * (target_leg / neg_sum)
            else:
                if pos_sum > 0:
                    res[pos_mask] = row[pos_mask] * (gross_exposure / pos_sum)

            return res

        return weights.apply(_normalize_row, axis=1)

    @staticmethod
    def apply_position_limits(weights: pd.DataFrame, max_position_size: float = 0.10) -> pd.DataFrame:
        """
        Clips position weights to [-max_position_size, +max_position_size].
        """
        return weights.clip(lower=-max_position_size, upper=max_position_size)
