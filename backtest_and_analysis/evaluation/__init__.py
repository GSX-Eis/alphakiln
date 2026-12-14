"""Unified panel evaluation for daily and Bar signals."""

from .calibration import (
    AdaptiveCalibrationDomain, REGISTERED_ADAPTIVE_CALIBRATIONS, REGISTERED_CALIBRATIONS,
    evaluate_interval_usability, resolve_interval_calibration,
)
from .engine import EngineResult, EvaluationEngine
from .labels import UnifiedReturnLabeler
from .spanning import SpanningRegressionResult, evaluate_spanning_regression
from .types import (
    AdaptiveCalibrationObservation, CalibrationEvidence, CalibrationMethod, CalibrationStatus, IntervalUsability,
    LongShortCountSeries, LongShortCountSummary, PortfolioMetrics, TimeSeriesPortfolioMetrics, YearlyPortfolioMetrics,
)

__all__ = [
    "AdaptiveCalibrationDomain", "AdaptiveCalibrationObservation", "CalibrationEvidence", "CalibrationMethod",
    "CalibrationStatus", "EngineResult", "EvaluationEngine", "IntervalUsability", "LongShortCountSeries",
    "LongShortCountSummary", "PortfolioMetrics", "REGISTERED_ADAPTIVE_CALIBRATIONS", "REGISTERED_CALIBRATIONS",
    "SpanningRegressionResult", "TimeSeriesPortfolioMetrics", "UnifiedReturnLabeler", "YearlyPortfolioMetrics",
    "evaluate_interval_usability", "evaluate_spanning_regression", "resolve_interval_calibration",
]
