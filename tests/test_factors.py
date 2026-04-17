import pytest
import pandas as pd
import numpy as np

from quantfactor.data.schema import MarketDataContainer
from quantfactor.factors.momentum import CrossSectionalMomentum, ExponentialMomentum
from quantfactor.factors.mean_reversion import ShortTermReversal, RollingZScoreReversion
from quantfactor.factors.transforms import FactorTransforms
from quantfactor.factors.registry import create_factor

@pytest.fixture
def sample_market_data():
    dates = pd.date_range("2023-01-01", periods=100, freq="D")
    np.random.seed(42)
    p_a = 100.0 * np.exp(np.cumsum(np.random.normal(0.001, 0.01, size=100)))
    p_b = 50.0 * np.exp(np.cumsum(np.random.normal(-0.001, 0.015, size=100)))
    close = pd.DataFrame({"A": p_a, "B": p_b}, index=dates)
    return MarketDataContainer(close=close)

def test_cross_sectional_momentum(sample_market_data):
    factor = CrossSectionalMomentum(lookback_period=20, skip_period=5, zscore_transform=True)
    panel = factor.compute(sample_market_data)

    assert panel.shape == (100, 2)
    assert panel.iloc[:20].isna().all().all() # Check warmup NaN
    
    # Check cross-sectional z-score properties (mean approx 0, std approx 1 across columns where non-NaN)
    valid_row = panel.iloc[30]
    assert pytest.approx(valid_row.mean(), abs=1e-5) == 0.0

def test_short_term_reversal(sample_market_data):
    factor = ShortTermReversal(lookback_period=5, zscore_transform=False, rank_transform=True)
    panel = factor.compute(sample_market_data)

    assert panel.shape == (100, 2)
    # Check percentile ranks in range [0, 1]
    valid_row = panel.dropna().iloc[10]
    assert (valid_row >= 0.0).all() and (valid_row <= 1.0).all()

def test_factor_transforms():
    dates = pd.date_range("2023-01-01", periods=2, freq="D")
    df = pd.DataFrame({"A": [1.0, 100.0], "B": [2.0, 2.0], "C": [3.0, 3.0]}, index=dates)

    winsorized = FactorTransforms.winsorize(df, lower_quantile=0.1, upper_quantile=0.9)
    assert winsorized.iloc[0, 0] <= 100.0

    zscored = FactorTransforms.zscore(df)
    assert pytest.approx(zscored.iloc[0].mean(), abs=1e-5) == 0.0

def test_factor_registry():
    mom = create_factor("momentum", lookback_period=50)
    assert isinstance(mom, CrossSectionalMomentum)

    rev = create_factor("short_term_reversal", lookback_period=5)
    assert isinstance(rev, ShortTermReversal)
