"""Feature engineering and anti-data-leakage tests (tests/test_features.py).

Verifies that `build_features` computes LAG_1, LAG_2, LAG_3, LAG_12, MEDIA_3M,
TRIMESTRE, and TEMPORADA_ALTA strictly from past observations of the same toll
plant, with zero cross-toll contamination and zero future leakage.
"""
import numpy as np
import pandas as pd
import pytest

from api.predictor import FEATURES, HIGH_SEASON, TARGET, TollPredictor, build_features


def _make_synthetic_toll_series() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=16, freq="MS")
    rows = []
    for code, base in [("TOLL_A", 10_000), ("TOLL_B", 50_000)]:
        for i, d in enumerate(dates):
            rows.append({
                "CODIGO_PEAJE": code,
                "NOMBRE_PEAJE": f"Name {code}",
                "DEPARTAMENTO": "Arequipa",
                "ADMINIST": "Concesionado",
                "ANIO": d.year,
                "MES": d.month,
                "FECHA": d,
                "VEH_TOTAL": base + (i + 1) * 100,
            })
    return pd.DataFrame(rows)


def test_exact_lag_and_rolling_mean_calculation():
    """LAG_1, LAG_2, LAG_3, LAG_12 and MEDIA_3M must match exact past values."""
    df = _make_synthetic_toll_series()
    feat = build_features(df)
    a = feat[feat["CODIGO_PEAJE"] == "TOLL_A"].sort_values("FECHA").reset_index(drop=True)

    # At index 12 (month 13, 2025-01):
    # flow[12] = 11300; t-1 is index 11 (11200), t-2 is 11100, t-3 is 11000, t-12 is index 0 (10100)
    row = a.loc[12]
    assert row["LAG_1"] == 11_200
    assert row["LAG_2"] == 11_100
    assert row["LAG_3"] == 11_000
    assert row["LAG_12"] == 10_100
    assert row["MEDIA_3M"] == pytest.approx((11_200 + 11_100 + 11_000) / 3.0)


def test_no_future_data_leakage():
    """Mutating future target values (t, t+1, ...) must NEVER change features at time t."""
    df_original = _make_synthetic_toll_series()
    df_tampered = df_original.copy()

    target_date = pd.Timestamp("2025-02-01")
    # Corrupt the target at target_date and all future dates with huge numbers
    df_tampered.loc[df_tampered["FECHA"] >= target_date, TARGET] = 9_999_999

    f_orig = build_features(df_original)
    f_tamp = build_features(df_tampered)

    row_orig = f_orig[(f_orig["CODIGO_PEAJE"] == "TOLL_A") & (f_orig["FECHA"] == target_date)][FEATURES]
    row_tamp = f_tamp[(f_tamp["CODIGO_PEAJE"] == "TOLL_A") & (f_tamp["FECHA"] == target_date)][FEATURES]

    pd.testing.assert_frame_equal(row_orig, row_tamp)


def test_no_cross_toll_leakage():
    """Lags of TOLL_B must never bleed from the last rows of TOLL_A."""
    df = _make_synthetic_toll_series()
    feat = build_features(df)
    b = feat[feat["CODIGO_PEAJE"] == "TOLL_B"].sort_values("FECHA").reset_index(drop=True)

    # First row of TOLL_B has no history for TOLL_B -> all lags must be NaN
    assert np.isnan(b.loc[0, "LAG_1"])
    assert np.isnan(b.loc[0, "LAG_12"])
    assert np.isnan(b.loc[0, "MEDIA_3M"])


def test_calendar_and_high_season_features():
    """TRIMESTRE must be in {1..4} and TEMPORADA_ALTA=1 only in Jan, Feb, Jul, Dec."""
    df = _make_synthetic_toll_series()
    feat = build_features(df)
    assert set(feat["TRIMESTRE"].unique()) <= {1, 2, 3, 4}
    for _, r in feat.iterrows():
        expected_high = 1 if r["MES"] in HIGH_SEASON else 0
        assert r["TEMPORADA_ALTA"] == expected_high


def test_recursive_forecast_feeds_predictions_as_lags():
    """In multi-step forecasting, step h+1 LAG_1 must equal the predicted flow at step h."""
    p = TollPredictor()
    res_m4 = p.predict("Camaná", 2026, 4)
    res_m5 = p.predict("Camaná", 2026, 5)
    assert res_m5["model_input"]["LAG_1"] == pytest.approx(res_m4["predicted_flow"], abs=1.0)
