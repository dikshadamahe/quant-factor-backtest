import pytest
import pandas as pd
import numpy as np

from quantfactor.statistics.performance import PerformanceMetrics
from quantfactor.statistics.hypothesis import HypothesisTesting
from quantfactor.statistics.multiple_testing import MultipleTestingCorrection

def test_performance_metrics_sharpe_and_drawdown():
    dates = pd.date_range("2023-01-01", periods=252, freq="D")
    np.random.seed(42)
    daily_rets = pd.Series(np.random.normal(0.001, 0.01, size=252), index=dates)

    sharpe = PerformanceMetrics.sharpe_ratio(daily_rets)
    sortino = PerformanceMetrics.sortino_ratio(daily_rets)
    max_dd, duration, dd_series = PerformanceMetrics.max_drawdown_details(daily_rets)

    assert sharpe > 0.0
    assert sortino > 0.0
    assert max_dd >= 0.0 and max_dd <= 1.0
    assert duration >= 0

def test_hypothesis_ic_stats():
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    factor = pd.DataFrame({
        "A": [1.0, 1.0, 1.0],
        "B": [2.0, 2.0, 2.0],
        "C": [3.0, 3.0, 3.0],
        "D": [4.0, 4.0, 4.0],
        "E": [5.0, 5.0, 5.0],
    }, index=dates)
    returns = pd.DataFrame({
        "A": [0.01, 0.01, 0.01],
        "B": [0.02, 0.02, 0.02],
        "C": [0.03, 0.03, 0.03],
        "D": [0.04, 0.04, 0.04],
        "E": [0.05, 0.05, 0.05],
    }, index=dates)

    # Factor and returns are perfectly rank correlated cross-sectionally => Rank IC should be 1.0
    ic_series = HypothesisTesting.compute_ic(factor, returns, method="spearman")
    assert ic_series.mean() == pytest.approx(1.0)

def test_multiple_testing_bonferroni_and_fdr():
    p_values = [0.001, 0.01, 0.04, 0.08, 0.50]
    
    bonf_rejected, bonf_p = MultipleTestingCorrection.bonferroni(p_values, alpha=0.05)
    bh_rejected, bh_p = MultipleTestingCorrection.benjamini_hochberg(p_values, fdr_target=0.05)

    # Bonferroni adjusted p = min(1, 5 * p)
    # p=0.001 -> 0.005 (Rejected)
    # p=0.01 -> 0.05 (Rejected)
    # p=0.04 -> 0.20 (Not rejected)
    assert bonf_rejected[0] == True
    assert bonf_rejected[1] == True
    assert bonf_rejected[2] == False

    # FDR is less conservative than Bonferroni
    assert bh_rejected.sum() >= bonf_rejected.sum()
