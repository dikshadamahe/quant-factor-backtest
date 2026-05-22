# Factor Construction Guide

QuantFactor provides a modular framework for designing, transforming, and validating quantitative signals.

## Mathematical Factor Definitions

### 1. Cross-Sectional Momentum (`CrossSectionalMomentum`)

Cross-Sectional Momentum ranks assets based on cumulative returns over a historical lookback window $L$, excluding a recent skip period $S$ to eliminate short-term reversal effects.

$$\text{RawMomentum}_{i, t} = \frac{P_{i, t - S}}{P_{i, t - L}} - 1$$

- **Lookback Period ($L$)**: Typically 252 trading days (~12 months).
- **Skip Period ($S$)**: Typically 21 trading days (~1 month).
- **Volatility Adjustment**: Optional scaling by rolling asset volatility $\sigma_{i, t}$:
  $$\text{VolAdjMomentum}_{i, t} = \frac{\text{RawMomentum}_{i, t}}{\sigma_{i, t} \cdot \sqrt{252}}$$

### 2. Short-Term Price Reversal (`ShortTermReversal`)

Short-term reversal captures asset price overreaction over short horizons (1 to 5 trading days).

$$\text{Reversal}_{i, t} = - \left( \frac{P_{i, t}}{P_{i, t - L}} - 1 \right)$$

### 3. Rolling Z-Score Reversion (`RollingZScoreReversion`)

Measures price deviation relative to its rolling moving average normalized by rolling standard deviation.

$$\text{ZScoreReversion}_{i, t} = - \left( \frac{P_{i, t} - \mu_{i, t, N}}{\sigma_{i, t, N}} \right)$$

where $\mu_{i, t, N}$ and $\sigma_{i, t, N}$ are calculated over rolling window $N$.

---

## Standard Factor Transformations (`FactorTransforms`)

1. **Winsorization**: Clips cross-sectional outliers per row $t$ at specified lower and upper quantiles (default: 1% and 99%).
2. **Cross-Sectional Z-Score**:
   $$z_{i, t} = \frac{f_{i, t} - \mu_t(f)}{\sigma_t(f)}$$
3. **Percentile Ranking**: Maps raw factor values into $[0.0, 1.0]$.

---

## How to Implement a Custom Factor

To add a new factor, create a subclass of `quantfactor.factors.Factor`:

```python
from quantfactor.factors.base import Factor
from quantfactor.data.schema import MarketDataContainer
import pandas as pd

class CustomFactor(Factor):
    def __init__(self, window: int = 20, **kwargs):
        super().__init__(name="CustomFactor", **kwargs)
        self.window = window

    def _compute_raw(self, data: MarketDataContainer) -> pd.DataFrame:
        close = data.close
        # Calculate raw factor panel (wide DataFrame)
        raw_signal = close.pct_change(self.window)
        return raw_signal
```
Register the factor in `quantfactor.factors.registry.FACTOR_REGISTRY` to enable instantiation via configuration files or CLI commands.
