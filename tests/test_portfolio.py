import pytest
import pandas as pd
import numpy as np

from quantfactor.portfolio.constraints import PortfolioConstraints
from quantfactor.portfolio.construction import PortfolioBuilder
from quantfactor.signals.generator import SignalGenerator

def test_portfolio_constraints_normalization():
    dates = pd.date_range("2023-01-01", periods=2, freq="D")
    raw_weights = pd.DataFrame({"A": [0.5, 0.8], "B": [-0.5, -0.2]}, index=dates)

    # Long-Short dollar neutral normalization (gross exposure = 1.0)
    norm = PortfolioConstraints.normalize_weights(raw_weights, gross_exposure=1.0, long_short=True)
    
    assert norm.loc[dates[0], "A"] == pytest.approx(0.5)
    assert norm.loc[dates[0], "B"] == pytest.approx(-0.5)
    assert norm.iloc[0].sum() == pytest.approx(0.0) # Net exposure = 0
    assert norm.iloc[0].abs().sum() == pytest.approx(1.0) # Gross exposure = 1.0

def test_position_limit_clipping():
    dates = pd.date_range("2023-01-01", periods=1, freq="D")
    raw = pd.DataFrame({"A": [0.30], "B": [-0.30], "C": [0.40]}, index=dates)
    clipped = PortfolioConstraints.apply_position_limits(raw, max_position_size=0.15)

    assert clipped.loc[dates[0], "A"] == pytest.approx(0.15)
    assert clipped.loc[dates[0], "B"] == pytest.approx(-0.15)
    assert clipped.loc[dates[0], "C"] == pytest.approx(0.15)

def test_portfolio_builder_quantiles():
    dates = pd.date_range("2023-01-01", periods=3, freq="D")
    factor_df = pd.DataFrame({
        "A": [1.0, 2.0, 3.0],
        "B": [2.0, 3.0, 4.0],
        "C": [3.0, 4.0, 5.0],
        "D": [4.0, 5.0, 6.0],
        "E": [5.0, 6.0, 7.0]
    }, index=dates)

    builder = PortfolioBuilder(weighting_scheme="equal", long_short=True, num_quantiles=5, gross_exposure=1.0)
    weights = builder.build_weights(factor_df)

    # Asset E is top quantile (Long), Asset A is bottom quantile (Short)
    assert weights.loc[dates[0], "E"] == pytest.approx(0.5)
    assert weights.loc[dates[0], "A"] == pytest.approx(-0.5)
    assert weights.loc[dates[0], "C"] == pytest.approx(0.0) # Middle quantile unallocated
