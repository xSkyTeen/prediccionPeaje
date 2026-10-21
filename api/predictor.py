"""Model loading, feature engineering and forecasting logic.

The feature engineering here MUST stay identical to the training notebook
(notebooks/Toll_Flow_Peru_Colab.ipynb, section 4) to avoid training/serving skew.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "artifacts"))

CAT = ["CODIGO_PEAJE", "DEPARTAMENTO", "ADMINIST"]
NUMF = ["MES", "TRIMESTRE", "TEMPORADA_ALTA", "LAG_1", "LAG_2", "LAG_3", "LAG_12", "MEDIA_3M"]
FEATURES = CAT + NUMF
TARGET = "VEH_TOTAL"
HIGH_SEASON = (1, 2, 7, 12)
MAX_HORIZON = 24  # months ahead of the last observed period

FEATURE_DOCS = {
    "CODIGO_PEAJE": "Unique identifier for the toll station (One-Hot Encoded, 73 active classes)",
    "DEPARTAMENTO": "Peruvian region / department where the toll operates (One-Hot Encoded, 20 regions)",
    "ADMINIST": "Management regime: Concesionado vs. No concesionado / Provías Nacional (One-Hot Encoded)",
    "MES": "Calendar month (1–12), standardized via StandardScaler",
    "TRIMESTRE": "Fiscal quarter of the year (1–4), capturing quarterly macro cycles",
    "TEMPORADA_ALTA": "Binary flag (1 in Jan, Feb, Jul, Dec; 0 otherwise) for holiday travel surges",
    "LAG_1": "Total vehicle flow 1 month prior (t - 1), capturing immediate momentum",
    "LAG_2": "Total vehicle flow 2 months prior (t - 2), capturing short-term trajectory",
    "LAG_3": "Total vehicle flow 3 months prior (t - 3), capturing quarterly lag",
    "LAG_12": "Total vehicle flow in the same month of the previous year (t - 12), capturing annual seasonality",
    "MEDIA_3M": "Rolling 3-month average flow mean(t-1, t-2, t-3), smoothing monthly volatility",
}

BENCHMARK_MODELS = [
    {
        "model": "HistGradientBoosting (Production)",
        "selected": True,
        "MAE": 6993.31,
        "RMSE": 16718.46,
        "MAPE_pct": 8.02,
        "R2": 0.9859,
        "CV_RMSE": 17614.70,
        "improvement_pct": 21.10,
    },
    {
        "model": "RandomForestRegressor",
        "selected": False,
        "MAE": 7171.66,
        "RMSE": 17292.26,
        "MAPE_pct": 7.21,
        "R2": 0.9850,
        "CV_RMSE": 17999.17,
        "improvement_pct": 18.39,
    },
    {
        "model": "Seasonal Naive Baseline (LAG_12)",
        "selected": False,
        "MAE": 11328.56,
        "RMSE": 21190.13,
        "MAPE_pct": 11.30,
        "R2": 0.9774,
        "CV_RMSE": None,
        "improvement_pct": 0.00,
    },
    {
        "model": "Ridge Regression (L2)",
        "selected": False,
        "MAE": 8855.38,
        "RMSE": 21352.25,
        "MAPE_pct": 11.36,
        "R2": 0.9771,
        "CV_RMSE": 19221.67,
        "improvement_pct": -0.77,
    },
]


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    """Same leakage-free features used in training (only past months)."""
    d = d.sort_values(["CODIGO_PEAJE", "FECHA"]).copy()
    g = d.groupby("CODIGO_PEAJE")[TARGET]
    for k in (1, 2, 3, 12):
        d[f"LAG_{k}"] = g.shift(k)
    d["MEDIA_3M"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
    d["TRIMESTRE"] = (d["MES"] - 1) // 3 + 1
    d["TEMPORADA_ALTA"] = d["MES"].isin(HIGH_SEASON).astype(int)
    return d


def _psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using reference-quantile bins."""
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


class PredictionError(ValueError):
    """Raised for invalid prediction requests (mapped to HTTP 4xx)."""


class TollPredictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        model_path = self.model_dir / "model.joblib"
        self.model = joblib.load(model_path)
        self.metadata = json.loads((self.model_dir / "metadata.json").read_text(encoding="utf-8"))
        h = pd.read_csv(self.model_dir / "history.csv", parse_dates=["FECHA"])
        self.history = h.sort_values(["CODIGO_PEAJE", "FECHA"]).reset_index(drop=True)
        self.last_period: pd.Timestamp = self.history.FECHA.max()

        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.version = f"{self.metadata.get('model', 'model')}-{digest[:8]}"
        self.trained_at = self.metadata.get("trained_at") or datetime.fromtimestamp(
            model_path.stat().st_mtime, tz=timezone.utc).isoformat()

        last = self.history[self.history.FECHA == self.last_period]
        self.active = last[last[TARGET] > 0].sort_values("NOMBRE_PEAJE")
        self._by_key = {}
        for _, r in self.active.iterrows():
            self._by_key[r.CODIGO_PEAJE.lower()] = r.CODIGO_PEAJE
            self._by_key[r.NOMBRE_PEAJE.lower()] = r.CODIGO_PEAJE
        self._monitoring_cache: dict | None = None
        self._model_info_cache: dict | None = None

    # ------------------------------------------------------------------ catalog
    def tolls(self) -> list[dict]:
        out = []
        for _, r in self.active.iterrows():
            h = self.history[(self.history.CODIGO_PEAJE == r.CODIGO_PEAJE)]
            last12 = h[h.FECHA > self.last_period - pd.DateOffset(months=12)][TARGET]
            prev12 = h[(h.FECHA <= self.last_period - pd.DateOffset(months=12)) &
                       (h.FECHA > self.last_period - pd.DateOffset(months=24))][TARGET]
            avg12 = float(last12.mean()) if len(last12) else 0.0
            avg_prev = float(prev12.mean()) if len(prev12) else avg12
            yoy_pct = round(((avg12 - avg_prev) / avg_prev) * 100, 1) if avg_prev > 0 else 0.0
            out.append({
                "code": r.CODIGO_PEAJE,
                "name": r.NOMBRE_PEAJE,
                "department": r.DEPARTAMENTO,
                "operator": r.ADMINIST,
                "last_flow": int(r[TARGET]),
                "avg_flow_12m": int(round(avg12)),
                "yoy_growth_pct": yoy_pct,
            })
        return out

    def resolve(self, toll: str) -> str:
        code = self._by_key.get(str(toll).strip().lower())
        if code is None:
            raise PredictionError(
                f"Toll '{toll}' not found or not operating in the last recorded month "
                f"({self.last_period:%Y-%m}). Use GET /tolls to list the {len(self.active)} active tolls.")
        return code

    def toll_history(self, toll: str, months: int | None = None) -> dict:
        code = self.resolve(toll)
        h = self.history[self.history.CODIGO_PEAJE == code]
        if months:
            h = h[h.FECHA > self.last_period - pd.DateOffset(months=months)]
        nz = self.history[(self.history.CODIGO_PEAJE == code) & (self.history[TARGET] > 0)]
        season = nz.groupby("MES")[TARGET].mean().reindex(range(1, 13)).fillna(0)
        info = h.iloc[-1]
        return {
            "code": code,
            "name": info.NOMBRE_PEAJE,
            "department": info.DEPARTAMENTO,
            "operator": info.ADMINIST,
            "points": [{"period": f"{d:%Y-%m}", "flow": int(v)} for d, v in zip(h.FECHA, h[TARGET])],
            "seasonality": [{"month": int(m), "avg_flow": int(v)} for m, v in season.items()],
        }

    # --------------------------------------------------------------- prediction
    def _predict_frame(self, f: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(f[FEATURES]), 0, None)

    def predict(self, toll: str, year: int, month: int) -> dict:
        code = self.resolve(toll)
        target = pd.Timestamp(year, month, 1)
        cols = ["CODIGO_PEAJE", "NOMBRE_PEAJE", "DEPARTAMENTO", "ADMINIST", "FECHA", "MES", TARGET]
        h = self.history[self.history.CODIGO_PEAJE == code][cols].copy()
        horizon = (target.year - self.last_period.year) * 12 + target.month - self.last_period.month
        mape = float(self.metadata["test_metrics"]["MAPE_%"]) / 100

        if horizon > MAX_HORIZON:
            raise PredictionError(f"Max horizon is {MAX_HORIZON} months after {self.last_period:%Y-%m}.")

        if horizon <= 0:  # back-test: one-step prediction using the real lags
            f = build_features(h)
            row = f[f.FECHA == target]
            if row.empty or row[["LAG_1", "LAG_2", "LAG_3", "LAG_12"]].isna().any(axis=None):
                raise PredictionError("Not enough history before that month to build the lag features.")
            p = float(self._predict_frame(row)[0])
            actual = int(row[TARGET].iloc[0])
            path, feats = [{"period": f"{target:%Y-%m}", "flow": round(p)}], row[FEATURES].iloc[0]
            kind = "backtest"
        else:  # recursive multi-step forecast: predictions become the lags of later months
            path, actual, kind = [], None, "forecast"
            for _ in range(horizon):
                nxt = h.FECHA.max() + pd.DateOffset(months=1)
                new = h.iloc[[-1]].assign(FECHA=nxt, MES=nxt.month, **{TARGET: np.nan})
                f = build_features(pd.concat([h, new])).iloc[[-1]]
                p = float(self._predict_frame(f)[0])
                h = pd.concat([h, new.assign(**{TARGET: p})])
                path.append({"period": f"{nxt:%Y-%m}", "flow": round(p)})
            feats = f[FEATURES].iloc[0]

        steps = max(horizon, 1)
        for i, pt in enumerate(path, start=1):
            band = mape * math.sqrt(i if kind == "forecast" else 1)
            pt["lower"], pt["upper"] = round(pt["flow"] * (1 - band)), round(pt["flow"] * (1 + band))

        hist = self.history[self.history.CODIGO_PEAJE == code].set_index("FECHA")[TARGET]
        prev_year = hist.get(target - pd.DateOffset(months=12))
        last_obs = int(hist.loc[self.last_period])
        pred = path[-1]["flow"]
        return {
            "toll_code": code,
            "toll_name": str(h.NOMBRE_PEAJE.iloc[0]),
            "department": str(feats["DEPARTAMENTO"]),
            "operator": str(feats["ADMINIST"]),
            "period": f"{target:%Y-%m}",
            "type": kind,
            "horizon_months": steps if kind == "forecast" else 0,
            "predicted_flow": pred,
            "lower": path[-1]["lower"],
            "upper": path[-1]["upper"],
            "actual_flow": actual,
            "same_month_last_year": None if prev_year is None or pd.isna(prev_year) else int(prev_year),
            "last_observed_flow": last_obs,
            "last_observed_period": f"{self.last_period:%Y-%m}",
            "forecast_path": path,
            "model_input": {k: (v.item() if hasattr(v, "item") else v) for k, v in feats.items()},
            "model_version": self.version,
        }

    # ---------------------------------------------------------------- metadata
    def model_info(self) -> dict:
        if self._model_info_cache is not None:
            return self._model_info_cache
        m = self.metadata
        data = build_features(self.history)
        data = data[data[TARGET] > 0].dropna(subset=NUMF)
        data = data[(data[["LAG_1", "LAG_12"]] > 0).all(axis=1)]
        cut = data.FECHA.max() - pd.DateOffset(months=11)
        train_df, test_df = data[data.FECHA < cut], data[data.FECHA >= cut].copy()
        test_df["PRED"] = self._predict_frame(test_df)

        # Stratified sample across magnitudes for Actual vs Predicted scatter plot
        test_sorted = test_df.sort_values(TARGET).reset_index(drop=True)
        idx = np.linspace(0, len(test_sorted) - 1, min(110, len(test_sorted)), dtype=int)
        scatter = [
            {
                "toll": str(r.NOMBRE_PEAJE),
                "period": f"{r.FECHA:%Y-%m}",
                "actual": int(r[TARGET]),
                "predicted": int(round(r.PRED)),
            }
            for _, r in test_sorted.iloc[idx].iterrows()
        ]

        self._model_info_cache = {
            "model_name": m.get("model"),
            "algorithm": "HistGradientBoostingRegressor (scikit-learn Pipeline)",
            "version": self.version,
            "trained_at": self.trained_at,
            "target": m.get("target", TARGET),
            "last_data_period": m.get("last_period"),
            "metrics": m.get("test_metrics", {}),
            "baseline_rmse": m.get("baseline_rmse"),
            "improvement_vs_baseline_pct": round(
                (m["baseline_rmse"] - m["test_metrics"]["RMSE"]) / m["baseline_rmse"] * 100, 2),
            "best_params": {k.replace("m__", ""): v for k, v in m.get("best_params", {}).items()},
            "features": [
                {
                    "name": f,
                    "kind": "Categorical (OneHotEncoder)" if f in CAT else "Numerical (StandardScaler)",
                    "description": FEATURE_DOCS.get(f, ""),
                }
                for f in m.get("features", FEATURES)
            ],
            "benchmarks": BENCHMARK_MODELS,
            "test_scatter": scatter,
            "dataset": {
                "source": "MTC / Provías Nacional — Vehicle flow registered at Peruvian toll stations (2014–2026 I)",
                "rows_raw": 11495,
                "rows_modeled": int(len(data)),
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "tolls_total": int(self.history.CODIGO_PEAJE.nunique()),
                "tolls_active": int(len(self.active)),
                "departments": int(self.history.DEPARTAMENTO.nunique()),
                "from": f"{self.history.FECHA.min():%Y-%m}",
                "to": f"{self.last_period:%Y-%m}",
            },
            "validation": "Strict temporal split: Apr 2025 – Mar 2026 (819 rows) held out as Test; TimeSeriesSplit(n_splits=3) + RandomizedSearchCV minimizing RMSE",
        }
        return self._model_info_cache

    # -------------------------------------------------------------- monitoring
    def monitoring(self) -> dict:
        """Data drift (PSI) + performance on the most recent 12 months. Cached (artifacts are immutable)."""
        if self._monitoring_cache is not None:
            return self._monitoring_cache
        data = build_features(self.history)
        data = data[data[TARGET] > 0].dropna(subset=NUMF)
        data = data[(data[["LAG_1", "LAG_12"]] > 0).all(axis=1)]
        cut = data.FECHA.max() - pd.DateOffset(months=11)
        ref, cur = data[data.FECHA < cut], data[data.FECHA >= cut]
        ref_recent = ref[ref.FECHA >= cut - pd.DateOffset(months=24)]  # post-COVID reference window

        drift = []
        for col in ["VEH_TOTAL", "LAG_1", "LAG_2", "LAG_3", "LAG_12", "MEDIA_3M"]:
            v = _psi(ref_recent[col].to_numpy(float), cur[col].to_numpy(float))
            status = "stable" if v < 0.1 else "moderate" if v < 0.25 else "drift"
            ref_m = float(ref_recent[col].mean())
            cur_m = float(cur[col].mean())
            drift.append({
                "feature": col,
                "psi": round(v, 4),
                "status": status,
                "ref_mean": round(ref_m),
                "cur_mean": round(cur_m),
                "shift_pct": round(((cur_m - ref_m) / ref_m) * 100, 2) if ref_m else 0.0,
            })

        cur = cur.assign(PRED=self._predict_frame(cur))
        monthly = []
        for d, g in cur.groupby("FECHA"):
            err = g.PRED - g[TARGET]
            monthly.append({
                "period": f"{d:%Y-%m}",
                "actual_total": int(g[TARGET].sum()),
                "predicted_total": int(g.PRED.sum()),
                "mape": round(float(np.mean(np.abs(err / g[TARGET])) * 100), 2),
                "rmse": round(float(np.sqrt(np.mean(err ** 2))), 1),
            })
        rec_mape = float(np.mean(np.abs((cur.PRED - cur[TARGET]) / cur[TARGET])) * 100)
        ref_mape = float(self.metadata["test_metrics"]["MAPE_%"])
        months_old = max(
            0,
            (pd.Timestamp.now().year - self.last_period.year) * 12 + pd.Timestamp.now().month - self.last_period.month,
        )

        n_drift = sum(d["status"] == "drift" for d in drift)
        perf_status = "ok" if rec_mape <= ref_mape * 1.25 else "degraded"
        fresh_status = "ok" if months_old <= 8 else "stale"
        overall = "healthy" if (n_drift == 0 and perf_status == "ok") else "attention"
        self._monitoring_cache = {
            "overall_status": overall,
            "retrain_recommended": bool(n_drift > 0 or perf_status != "ok" or fresh_status != "ok"),
            "drift": drift,
            "drift_thresholds": {"stable": 0.1, "moderate": 0.25},
            "performance": {
                "recent_mape": round(rec_mape, 2),
                "reference_mape": round(ref_mape, 2),
                "status": perf_status,
                "monthly": monthly,
            },
            "data_freshness": {
                "last_period": f"{self.last_period:%Y-%m}",
                "months_since": int(months_old),
                "status": fresh_status,
            },
        }
        return self._monitoring_cache
