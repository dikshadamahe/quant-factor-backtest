"""
QuantFactor — Research-Grade Quantitative Factor Research & Backtesting Engine
"""

__version__ = "1.0.0"

from .data import MarketDataContainer, DataLoader, DataValidator, PointInTimeAligner
from .factors import Factor, CrossSectionalMomentum, ShortTermReversal, create_factor
from .portfolio import PortfolioBuilder, PortfolioConstraints
from .execution import TransactionCostModel, ExecutionEngine
from .backtest import BacktestEngine, BacktestResult
from .statistics import PerformanceMetrics, HypothesisTesting, MultipleTestingCorrection
from .validation import WalkForwardValidator, LookaheadLeakageTester, ExperimentRegistry
from .risk import RiskAnalytics
from .diagnostics import FactorDiagnostics, RegimeAnalysis
from .reporting import ResearchPlotter, ResearchReportGenerator

__all__ = [
    "MarketDataContainer",
    "DataLoader",
    "DataValidator",
    "PointInTimeAligner",
    "Factor",
    "CrossSectionalMomentum",
    "ShortTermReversal",
    "create_factor",
    "PortfolioBuilder",
    "PortfolioConstraints",
    "TransactionCostModel",
    "ExecutionEngine",
    "BacktestEngine",
    "BacktestResult",
    "PerformanceMetrics",
    "HypothesisTesting",
    "MultipleTestingCorrection",
    "WalkForwardValidator",
    "LookaheadLeakageTester",
    "ExperimentRegistry",
    "RiskAnalytics",
    "FactorDiagnostics",
    "RegimeAnalysis",
    "ResearchPlotter",
    "ResearchReportGenerator",
]
