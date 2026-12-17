"""Compatibility bridge re-exporting UnsupervisedTollEngine as TollPredictor."""
from __future__ import annotations

from .unsupervised import (
    ANOMALY_FEATURES,
    FEATURES,
    HIGH_SEASON,
    HISTORY_COLUMNS,
    MODEL_DIR,
    PROFILE_FEATURES,
    ROOT,
    TARGET,
    AnalysisError,
    UnsupervisedTollEngine,
    build_anomaly_features,
    build_cluster_catalog,
    build_toll_profiles,
    consolidate_raw_dataframe,
)

TollPredictor = UnsupervisedTollEngine
PredictionError = AnalysisError
build_features = build_anomaly_features

__all__ = [
    "ANOMALY_FEATURES",
    "FEATURES",
    "HIGH_SEASON",
    "HISTORY_COLUMNS",
    "MODEL_DIR",
    "PROFILE_FEATURES",
    "ROOT",
    "TARGET",
    "AnalysisError",
    "PredictionError",
    "TollPredictor",
    "UnsupervisedTollEngine",
    "build_anomaly_features",
    "build_cluster_catalog",
    "build_features",
    "build_toll_profiles",
    "consolidate_raw_dataframe",
]
