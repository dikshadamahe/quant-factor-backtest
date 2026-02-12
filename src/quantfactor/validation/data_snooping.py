from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional
import pandas as pd

from ..statistics.multiple_testing import MultipleTestingCorrection

@dataclass
class ExperimentRecord:
    experiment_id: str
    factor_name: str
    hypothesis: str
    params: dict[str, Any]
    in_sample_range: tuple[str, str]
    out_of_sample_range: tuple[str, str]
    raw_p_value: float
    sharpe_ratio: float
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

class ExperimentRegistry:
    """
    Tracks and audits factor research trials to prevent silent data snooping & p-hacking.
    """

    def __init__(self):
        self.experiments: list[ExperimentRecord] = []

    def log_experiment(
        self,
        factor_name: str,
        hypothesis: str,
        params: dict[str, Any],
        in_sample_range: tuple[str, str],
        out_of_sample_range: tuple[str, str],
        raw_p_value: float,
        sharpe_ratio: float,
    ) -> ExperimentRecord:
        exp_id = f"EXP_{len(self.experiments) + 1:04d}"
        rec = ExperimentRecord(
            experiment_id=exp_id,
            factor_name=factor_name,
            hypothesis=hypothesis,
            params=params,
            in_sample_range=in_sample_range,
            out_of_sample_range=out_of_sample_range,
            raw_p_value=raw_p_value,
            sharpe_ratio=sharpe_ratio,
        )
        self.experiments.append(rec)
        return rec

    def audit_multiple_testing(self, alpha: float = 0.05) -> pd.DataFrame:
        """
        Applies Bonferroni and Benjamini-Hochberg FDR adjustments across all logged experiments.
        """
        if not self.experiments:
            return pd.DataFrame()

        names = [e.experiment_id + "_" + e.factor_name for e in self.experiments]
        p_vals = [e.raw_p_value for e in self.experiments]

        df = MultipleTestingCorrection.create_correction_report(names, p_vals, alpha=alpha)
        df["sharpe_ratio"] = [e.sharpe_ratio for e in self.experiments]
        df["hypothesis"] = [e.hypothesis for e in self.experiments]
        return df
