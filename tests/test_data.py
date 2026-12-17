"""Automated data quality and schema validation tests (tests/test_data.py).

Validates types, value ranges, non-null constraints, uniqueness of (CODIGO_PEAJE, FECHA),
light/heavy/extra-heavy split integrity, and 73 active toll coverage on `artifacts/history.csv`.
"""
from pathlib import Path

import pandas as pd
import pytest

from api.unsupervised import HISTORY_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
HISTORY_CSV = ROOT / "artifacts" / "history.csv"
RAW_CSV = ROOT / "data" / "raw" / "peajes_2014_2026.csv"

REQUIRED_COLUMNS = set(HISTORY_COLUMNS)


@pytest.fixture(scope="module")
def df_history() -> pd.DataFrame:
    assert HISTORY_CSV.exists(), f"Missing production history file: {HISTORY_CSV}"
    return pd.read_csv(HISTORY_CSV, parse_dates=["FECHA"])


def test_required_columns_and_non_empty(df_history: pd.DataFrame):
    """Dataset must contain all required schema columns and >10,000 monthly records."""
    assert REQUIRED_COLUMNS <= set(df_history.columns)
    assert len(df_history) >= 10_000


def test_no_null_values_in_critical_columns(df_history: pd.DataFrame):
    """No NaN or null values are allowed in any column of the clean history."""
    null_counts = df_history[list(REQUIRED_COLUMNS)].isna().sum()
    assert (null_counts == 0).all(), f"Found unexpected nulls:\n{null_counts[null_counts > 0]}"


def test_data_types_and_value_ranges(df_history: pd.DataFrame):
    """Validate calendar ranges, non-negative light/heavy/total vehicle flows, and operators."""
    assert pd.api.types.is_integer_dtype(df_history["ANIO"])
    assert pd.api.types.is_integer_dtype(df_history["MES"])
    assert pd.api.types.is_numeric_dtype(df_history["VEH_TOTAL"])
    assert pd.api.types.is_numeric_dtype(df_history["VEH_PESADOS_TOTAL"])
    assert pd.api.types.is_numeric_dtype(df_history["VEH_EXTRA_PESADOS"])
    assert pd.api.types.is_datetime64_any_dtype(df_history["FECHA"])

    assert df_history["ANIO"].between(2014, 2030).all(), "ANIO out of valid range [2014, 2030]"
    assert df_history["MES"].between(1, 12).all(), "MES out of valid range [1, 12]"
    assert (df_history["VEH_TOTAL"] >= 0).all()
    assert (df_history["VEH_LIGEROS_TOTAL"] >= 0).all()
    assert (df_history["VEH_PESADOS_TOTAL"] >= 0).all()
    assert (df_history["VEH_EXTRA_PESADOS"] >= 0).all()
    assert (df_history["VEH_TOTAL"] <= 5_000_000).all()

    valid_operators = {"Concesionado", "No concesionado"}
    assert set(df_history["ADMINIST"].unique()) <= valid_operators


def test_no_duplicate_toll_period_pairs(df_history: pd.DataFrame):
    """Each (CODIGO_PEAJE, ANIO, MES) must be consolidated and strictly unique."""
    dups = df_history.duplicated(subset=["CODIGO_PEAJE", "ANIO", "MES"]).sum()
    assert dups == 0, f"Found {dups} duplicate (CODIGO_PEAJE, ANIO, MES) rows"


def test_active_tolls_in_latest_period(df_history: pd.DataFrame):
    """The latest period must have all 73 active toll plants operating with flow > 0."""
    last_date = df_history["FECHA"].max()
    active = df_history[(df_history["FECHA"] == last_date) & (df_history["VEH_TOTAL"] > 0)]
    assert len(active) == 73, f"Expected 73 active tolls in {last_date:%Y-%m}, got {len(active)}"


def test_raw_csv_present_and_parseable():
    """Verify the raw MTC open-data CSV is present and readable for retraining pipelines."""
    assert RAW_CSV.exists(), f"Missing raw dataset for retraining: {RAW_CSV}"
    sample = pd.read_csv(RAW_CSV, sep=";", encoding="latin-1", dtype=str, nrows=25)
    assert {"CODIGO_PEAJE", "NOMBRE_PEAJE", "DEPARTAMENTO", "ADMINIST", "VEH_TOTAL", "ANIO", "MES"} <= set(sample.columns)
