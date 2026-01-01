import numpy as np
import pandas as pd
from typing import Sequence

class MultipleTestingCorrection:
    """
    Multiple testing correction algorithms for quantitative factor discovery:
    - Bonferroni Correction (FWER control)
    - Benjamini-Hochberg FDR Correction (False Discovery Rate control)
    """

    @staticmethod
    def bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        """
        Applies Bonferroni Family-Wise Error Rate (FWER) correction.

        Returns:
            rejected: Boolean array indicating which hypotheses are statistically significant.
            adjusted_p_values: Adjusted p-values array clipped to [0, 1].
        """
        p_arr = np.asarray(p_values, dtype=float)
        m = len(p_arr)
        if m == 0:
            return np.array([]), np.array([])
        adjusted_p = np.minimum(1.0, p_arr * m)
        rejected = adjusted_p <= alpha
        return rejected, adjusted_p

    @staticmethod
    def benjamini_hochberg(p_values: Sequence[float], fdr_target: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        """
        Applies Benjamini-Hochberg False Discovery Rate (FDR) correction.

        Returns:
            rejected: Boolean array of decisions.
            adjusted_p_values: Monotonized FDR adjusted p-values array.
        """
        p_arr = np.asarray(p_values, dtype=float)
        m = len(p_arr)
        if m == 0:
            return np.array([]), np.array([])

        sorted_indices = np.argsort(p_arr)
        sorted_p = p_arr[sorted_indices]

        # Calculate BH adjusted p-values: p * m / rank
        ranks = np.arange(1, m + 1)
        bh_p = sorted_p * m / ranks

        # Monotonize adjusted p-values backwards
        bh_p_monotone = np.minimum.accumulate(bh_p[::-1])[::-1]
        bh_p_monotone = np.minimum(1.0, bh_p_monotone)

        # Restore original order
        adjusted_p = np.zeros(m)
        adjusted_p[sorted_indices] = bh_p_monotone
        rejected = adjusted_p <= fdr_target

        return rejected, adjusted_p

    @classmethod
    def create_correction_report(
        cls,
        hypothesis_names: list[str],
        p_values: list[float],
        alpha: float = 0.05
    ) -> pd.DataFrame:
        """
        Generates comprehensive multiple testing correction summary table.
        """
        p_arr = np.array(p_values)
        bonf_rejected, bonf_p = cls.bonferroni(p_arr, alpha=alpha)
        bh_rejected, bh_p = cls.benjamini_hochberg(p_arr, fdr_target=alpha)

        df = pd.DataFrame({
            "hypothesis": hypothesis_names,
            "raw_p_value": p_arr,
            "bonferroni_p": bonf_p,
            "bonferroni_sig": bonf_rejected,
            "bh_fdr_p": bh_p,
            "bh_fdr_sig": bh_rejected,
            "raw_sig_at_05": p_arr <= alpha
        })
        return df
