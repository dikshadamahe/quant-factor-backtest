import pandas as pd
import numpy as np
from ..data.point_in_time import PointInTimeAligner

class LookaheadLeakageTester:
    """
    Test harness for detecting look-ahead bias and timestamp misalignment.
    """

    @staticmethod
    def inject_future_leakage(factor_panel: pd.DataFrame, shift_future_periods: int = 1) -> pd.DataFrame:
        """
        Intentionally introduces look-ahead bias by shifting factor values into the past
        (making future values available early at timestamp t).
        """
        return factor_panel.shift(-shift_future_periods)

    @staticmethod
    def verify_pipeline_integrity(
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        max_acceptable_future_corr: float = 0.25
    ) -> bool:
        """
        Audits factor panel against future returns to ensure no look-ahead leakage.
        Returns True if pipeline passes audit (no leakage), False if suspicious leakage detected.
        """
        leakage_metrics = PointInTimeAligner.detect_future_leakage(factor_panel, returns_panel, max_future_lags=3)
        for key, corr_val in leakage_metrics.items():
            if abs(corr_val) > max_acceptable_future_corr:
                return False
        return True
