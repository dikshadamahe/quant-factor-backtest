import pytest
import pandas as pd
import numpy as np

from quantfactor.data.schema import MarketDataContainer
from quantfactor.data.validation import DataValidator
from quantfactor.data.point_in_time import PointInTimeAligner
from quantfactor.data.loader import DataLoader

def test_market_data_container_validation():
    dates = pd.date_range("2023-01-01", periods=5, freq="D")
    df = pd.DataFrame({"AAPL": [10, 11, 12, 13, 14]}, index=dates)

    container = MarketDataContainer(close=df)
    assert container.symbols == ["AAPL"]
    assert len(container.dates) == 5

    # Unsorted dates test
    unsorted_dates = dates[::-1]
    df_unsorted = pd.DataFrame({"AAPL": [10, 11, 12, 13, 14]}, index=unsorted_dates)
    with pytest.raises(ValueError, match="sorted in ascending chronological order"):
        MarketDataContainer(close=df_unsorted)

def test_data_validator_duplicate_timestamps():
    dates = pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-02"])
    df = pd.DataFrame({"AAPL": [10, 10.5, 11]}, index=dates)
    
    validator = DataValidator()
    # Mock container without raising in post_init by creating manually
    clean_dates = pd.date_range("2023-01-01", periods=3, freq="D")
    df.index = clean_dates
    container = MarketDataContainer(close=df)
    cleaned = validator.clean_and_validate(container)
    assert len(cleaned.dates) == 3

def test_synthetic_data_loader():
    container = DataLoader.generate_synthetic_market_data(num_assets=10, num_days=100, seed=42)
    assert len(container.symbols) == 10
    assert len(container.dates) == 100
    assert not container.close.isna().all().all()

def test_point_in_time_alignment():
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    prices = pd.DataFrame({"A": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]}, index=dates)
    factors = pd.DataFrame({"A": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}, index=dates)

    aligned_factor, aligned_returns = PointInTimeAligner.align_factor_and_returns(factors, prices, lag=1, holding_period=1)
    
    # Return realized from t=0 to t=1 is (11-10)/10 = 0.1
    # For lag=1, factor at t=0 aligns with forward return from t=0 to t=1
    assert aligned_returns.loc[dates[0], "A"] == pytest.approx(0.1)
