"""Unsupervised feature engineering & causal anti-leakage tests (tests/test_features.py).

Verifies:
1. `build_toll_profiles` creates exact structural profile features for active stations without NaNs.
2. `build_anomaly_features` computes MOM_PCT, YOY_PCT, DEV_FROM_TREND, and HEAVY_SHIFT
   strictly from causal past observations (zero future leakage, zero cross-toll leakage).
"""
import numpy as np
import pandas as pd
import pytest

from api.unsupervised import (
    ANOMALY_FEATURES,
    PROFILE_FEATURES,
    TARGET,
    build_anomaly_features,
    build_toll_profiles,
)


def _make_synthetic_toll_series() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=16, freq="MS")
    rows = []
    for code, base, heavy_ratio in [("TOLL_A", 10_000, 0.30), ("TOLL_B", 50_000, 0.55)]:
        for i, d in enumerate(dates):
            tot = base + (i + 1) * 100
            heavy = int(round(tot * heavy_ratio))
            rows.append({
                "CODIGO_PEAJE": code,
                "NOMBRE_PEAJE": f"Name {code}",
                "DEPARTAMENTO": "Arequipa",
                "ADMINIST": "Concesionado",
                "ANIO": d.year,
                "MES": d.month,
                "FECHA": d,
                "VEH_LIGEROS_TOTAL": tot - heavy,
                "VEH_PESADOS_TOTAL": heavy,
                "VEH_EXTRA_PESADOS": int(round(heavy * 0.40)),
                "VEH_TOTAL": tot,
            })
    return pd.DataFrame(rows)


def test_toll_profiles_structure_and_bounds():
    """Profile builder must produce bounded, non-null unsupervised features per active toll."""
    df = _make_synthetic_toll_series()
    prof = build_toll_profiles(df)
    assert len(prof) == 2
    assert set(PROFILE_FEATURES) <= set(prof.columns)
    assert not prof[PROFILE_FEATURES].isna().any(axis=None)
    assert prof["HEAVY_RATIO"].between(0.0, 1.0).all()
    assert prof["EXTRA_HEAVY_RATIO"].between(0.0, 1.0).all()
    assert prof["SEASONALITY_IDX"].between(0.75, 1.65).all()
    assert prof["VOLATILITY_IQR"].between(0.0, 0.70).all()


def test_exact_anomaly_deviation_calculation():
    """MOM_PCT, YOY_PCT, DEV_FROM_TREND, and HEAVY_SHIFT must match causal formulas."""
    df = _make_synthetic_toll_series()
    feat = build_anomaly_features(df, dropna_valid=False)
    a = feat[feat["CODIGO_PEAJE"] == "TOLL_A"].sort_values("FECHA").reset_index(drop=True)

    # Index 12 (2025-01): flow=11300; lag1=11200, lag12=10100; trailing 12M values = [10100..11200] -> median=10650
    row = a.loc[12]
    assert row["MOM_PCT"] == pytest.approx((11300 - 11200) / 11200, abs=1e-5)
    assert row["YOY_PCT"] == pytest.approx((11300 - 10100) / 10100, abs=1e-5)
    assert row["DEV_FROM_TREND"] == pytest.approx((11300 - 10650) / 10650, abs=1e-5)
    assert abs(row["HEAVY_SHIFT"]) < 0.01


def test_no_future_data_leakage_in_baseline_windows():
    """Mutating future values (t+1, ...) must NEVER change trailing baseline or features at time t."""
    df_orig = _make_synthetic_toll_series()
    df_tampered = df_orig.copy()

    target_date = pd.Timestamp("2025-02-01")
    # Corrupt strictly future periods (> target_date)
    df_tampered.loc[df_tampered["FECHA"] > target_date, TARGET] = 9_999_999
    df_tampered.loc[df_tampered["FECHA"] > target_date, "VEH_PESADOS_TOTAL"] = 9_000_000

    f_orig = build_anomaly_features(df_orig, dropna_valid=False)
    f_tamp = build_anomaly_features(df_tampered, dropna_valid=False)

    r_orig = f_orig[(f_orig["CODIGO_PEAJE"] == "TOLL_A") & (f_orig["FECHA"] == target_date)][ANOMALY_FEATURES]
    r_tamp = f_tamp[(f_tamp["CODIGO_PEAJE"] == "TOLL_A") & (f_tamp["FECHA"] == target_date)][ANOMALY_FEATURES]
    pd.testing.assert_frame_equal(r_orig, r_tamp)


def test_no_cross_toll_leakage():
    """Trailing lags and rolling medians of TOLL_B must never bleed from TOLL_A."""
    df = _make_synthetic_toll_series()
    feat = build_anomaly_features(df, dropna_valid=False)
    b = feat[feat["CODIGO_PEAJE"] == "TOLL_B"].sort_values("FECHA").reset_index(drop=True)

    assert np.isnan(b.loc[0, "LAG_1"])
    assert np.isnan(b.loc[0, "LAG_12"])
    assert np.isnan(b.loc[0, "ROLL_MED_12"])
