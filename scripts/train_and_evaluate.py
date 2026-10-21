"""Automated MLOps Retraining, Evaluation & Quality Gate Pipeline (scripts/train_and_evaluate.py).

1. Loads raw MTC open data (`data/raw/peajes_2014_2026.csv`).
2. Cleans and consolidates duplicate (CODIGO_PEAJE, ANIO, MES) pairs.
3. Builds the 11 leakage-free lag, rolling-mean, and calendar features.
4. Performs strict temporal split (last 12 months held out as Test) and
   TimeSeriesSplit(n_splits=3) hyperparameter optimization via RandomizedSearchCV.
5. Enforces an MLOps Quality Gate: the newly trained model is promoted to
   `artifacts/` ONLY if R² >= 0.95 and RMSE improves over the Seasonal Naive Baseline (LAG_12).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "peajes_2014_2026.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

TXT = ["CODIGO_PEAJE", "NOMBRE_PEAJE", "DEPARTAMENTO", "ADMINIST"]
NUM = ["VEH_LIGEROS_TOTAL", "VEH_PESADOS_TOTAL", "VEH_TOTAL", "ANIO", "MES"]
CAT = ["CODIGO_PEAJE", "DEPARTAMENTO", "ADMINIST"]
NUMF = ["MES", "TRIMESTRE", "TEMPORADA_ALTA", "LAG_1", "LAG_2", "LAG_3", "LAG_12", "MEDIA_3M"]
FEATURES = CAT + NUMF
TARGET = "VEH_TOTAL"

MIN_R2_THRESHOLD = 0.95


def crear_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values(["CODIGO_PEAJE", "FECHA"]).copy()
    g = d.groupby("CODIGO_PEAJE")["VEH_TOTAL"]
    for k in (1, 2, 3, 12):
        d[f"LAG_{k}"] = g.shift(k)
    d["MEDIA_3M"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
    d["TRIMESTRE"] = (d["MES"] - 1) // 3 + 1
    d["TEMPORADA_ALTA"] = d["MES"].isin([1, 2, 7, 12]).astype(int)
    return d


def prep() -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", StandardScaler(), NUMF),
    ])


def metricas(y: pd.Series, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 0, None)
    return {
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(math.sqrt(mean_squared_error(y, p))),
        "MAPE_%": float(np.mean(np.abs((y - p) / y)) * 100),
        "R2": float(r2_score(y, p)),
    }


def main() -> int:
    print("=" * 72)
    print("🚀 MLOps AUTOMATED RETRAINING PIPELINE — TOLL FLOW PERU")
    print("=" * 72)
    if not RAW_CSV.exists():
        print(f"ERROR: Raw dataset not found at {RAW_CSV}", file=sys.stderr)
        return 1

    raw = pd.read_csv(RAW_CSV, sep=";", encoding="latin-1", dtype=str)
    df = raw[TXT + NUM].copy()
    for c in TXT:
        df[c] = df[c].str.strip()
    for c in NUM:
        df[c] = pd.to_numeric(df[c].str.replace(r"\s", "", regex=True), errors="coerce")
    df = df.dropna()

    df = (
        df.sort_values("VEH_TOTAL", ascending=False)
        .groupby(["CODIGO_PEAJE", "ANIO", "MES"], as_index=False)
        .agg(
            NOMBRE_PEAJE=("NOMBRE_PEAJE", "first"),
            DEPARTAMENTO=("DEPARTAMENTO", "first"),
            ADMINIST=("ADMINIST", "first"),
            VEH_TOTAL=("VEH_TOTAL", "sum"),
        )
    )
    df["FECHA"] = pd.to_datetime(dict(year=df.ANIO, month=df.MES, day=1))
    df = df.sort_values(["CODIGO_PEAJE", "FECHA"]).reset_index(drop=True)
    print(f"✔ Consolidated dataset: {len(df):,} rows | Period: {df.FECHA.min():%Y-%m} -> {df.FECHA.max():%Y-%m}")

    data = crear_features(df)
    data = data[data[TARGET] > 0].dropna(subset=NUMF)
    data = data[(data[["LAG_1", "LAG_12"]] > 0).all(axis=1)].sort_values("FECHA").reset_index(drop=True)

    corte = data.FECHA.max() - pd.DateOffset(months=11)
    train, test = data[data.FECHA < corte], data[data.FECHA >= corte]
    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_te, y_te = test[FEATURES], test[TARGET]

    filas_12m = int((train.FECHA > train.FECHA.max() - pd.DateOffset(months=12)).sum())
    tscv = TimeSeriesSplit(n_splits=3, test_size=filas_12m)

    busquedas = {
        "Ridge": (Ridge(), {"m__alpha": [0.1, 1, 10, 100]}),
        "RandomForest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {"m__n_estimators": [100, 200], "m__max_depth": [8, 12, 16, None], "m__min_samples_leaf": [1, 3, 5]},
        ),
        "GradientBoosting": (
            HistGradientBoostingRegressor(random_state=42),
            {
                "m__learning_rate": [0.03, 0.05, 0.1],
                "m__max_iter": [200, 400],
                "m__max_depth": [4, 6, 8, None],
                "m__min_samples_leaf": [10, 20, 40],
            },
        ),
    }

    resultados = {"Baseline (LAG_12)": metricas(y_te, X_te["LAG_12"])}
    modelos, mejores_params = {}, {}

    for nombre, (est, grid) in busquedas.items():
        s = RandomizedSearchCV(
            Pipeline([("prep", prep()), ("m", est)]),
            grid,
            n_iter=8,
            cv=tscv,
            scoring="neg_root_mean_squared_error",
            random_state=42,
            n_jobs=-1,
        )
        s.fit(X_tr, y_tr)
        modelos[nombre], mejores_params[nombre] = s.best_estimator_, s.best_params_
        r = metricas(y_te, s.predict(X_te))
        r["CV_RMSE"] = float(-s.best_score_)
        resultados[nombre] = r
        print(f"  • {nombre:17s} | CV_RMSE: {r['CV_RMSE']:,.1f} | Test RMSE: {r['RMSE']:,.1f} | R²: {r['R2']:.4f}")

    mejor = min(modelos, key=lambda k: resultados[k]["CV_RMSE"])
    modelo = modelos[mejor]
    best_metrics = resultados[mejor]
    baseline_rmse = resultados["Baseline (LAG_12)"]["RMSE"]

    print("-" * 72)
    print(f"🏆 Selected Champion Model: {mejor}")
    print(f"   Test RMSE: {best_metrics['RMSE']:,.2f} (Baseline: {baseline_rmse:,.2f})")
    print(f"   Test R²  : {best_metrics['R2']:.4f} (Min Threshold: {MIN_R2_THRESHOLD})")

    # Quality Gate check before promoting model to production
    if best_metrics["R2"] < MIN_R2_THRESHOLD or best_metrics["RMSE"] >= baseline_rmse:
        print("❌ QUALITY GATE FAILED: Model did not beat baseline or R² threshold. Aborting promotion.", file=sys.stderr)
        return 2

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, ARTIFACTS_DIR / "model.joblib")
    df.to_csv(ARTIFACTS_DIR / "history.csv", index=False)
    metadata = {
        "model": mejor,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "features": FEATURES,
        "target": TARGET,
        "best_params": {k: str(v) for k, v in mejores_params[mejor].items()},
        "test_metrics": {k: float(v) for k, v in best_metrics.items()},
        "baseline_rmse": float(baseline_rmse),
        "last_period": str(df.FECHA.max().date()),
    }
    (ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"✅ QUALITY GATE PASSED: Artifacts promoted to {ARTIFACTS_DIR}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
