from typing import Any, Type
from .base import Factor
from .momentum import CrossSectionalMomentum, ExponentialMomentum
from .mean_reversion import ShortTermReversal, RollingZScoreReversion, MovingAverageDeviation

FACTOR_REGISTRY: dict[str, Type[Factor]] = {
    "momentum": CrossSectionalMomentum,
    "cross_sectional_momentum": CrossSectionalMomentum,
    "exponential_momentum": ExponentialMomentum,
    "short_term_reversal": ShortTermReversal,
    "mean_reversion": ShortTermReversal,
    "rolling_zscore_reversion": RollingZScoreReversion,
    "moving_average_deviation": MovingAverageDeviation,
}

def create_factor(factor_name: str, **kwargs: Any) -> Factor:
    """
    Factory function to instantiate factor object by name from configuration.
    """
    key = factor_name.lower().strip()
    if key not in FACTOR_REGISTRY:
        raise ValueError(f"Unknown factor '{factor_name}'. Available factors: {list(FACTOR_REGISTRY.keys())}")
    factor_cls = FACTOR_REGISTRY[key]
    return factor_cls(**kwargs)
