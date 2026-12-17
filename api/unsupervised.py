"""Unsupervised Machine Learning Engine for Toll Flow Peru (api/unsupervised.py).

Implements two complementary unsupervised ML tasks on the Peruvian MTC / Provías Nacional dataset:
1. Operational Toll Clustering (PCA 2D + K-Means) across 5 station-level structural features:
   LOG_FLOW, HEAVY_RATIO, EXTRA_HEAVY_RATIO, SEASONALITY_IDX, VOLATILITY_IQR.
2. Causal Multivariate Temporal Anomaly Detection (Isolation Forest) across 4 deviation features:
   MOM_PCT, YOY_PCT, DEV_FROM_TREND, HEAVY_SHIFT.

Feature engineering here is shared identically between training (`scripts/train_and_evaluate.py`),
live inference (`UnsupervisedTollEngine`), and web retraining (`api/data_manager.py`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "artifacts"))

PROFILE_FEATURES = ["LOG_FLOW", "HEAVY_RATIO", "EXTRA_HEAVY_RATIO", "SEASONALITY_IDX", "VOLATILITY_IQR"]
ANOMALY_FEATURES = ["MOM_PCT", "YOY_PCT", "DEV_FROM_TREND", "HEAVY_SHIFT"]
MONITORING_FEATURES = ["VEH_TOTAL", "HEAVY_SHARE", "MOM_PCT", "YOY_PCT", "DEV_FROM_TREND", "ANOMALY_SCORE"]
FEATURES = PROFILE_FEATURES + ANOMALY_FEATURES
TARGET = "VEH_TOTAL"
HIGH_SEASON = (1, 2, 7, 12)

HISTORY_COLUMNS = [
    "CODIGO_PEAJE",
    "ANIO",
    "MES",
    "NOMBRE_PEAJE",
    "DEPARTAMENTO",
    "ADMINIST",
    "VEH_LIGEROS_TOTAL",
    "VEH_PESADOS_TOTAL",
    "VEH_EXTRA_PESADOS",
    "VEH_TOTAL",
    "FECHA",
]

FEATURE_DOCS = [
    {
        "name": "LOG_FLOW",
        "branch": "Clustering (PCA + K-Means)",
        "transformer": "StandardScaler -> PCA(2D)",
        "description": "Log10 median monthly traffic volume over recent 36 months (logarithmic scale harmonization)",
    },
    {
        "name": "HEAVY_RATIO",
        "branch": "Clustering (PCA + K-Means)",
        "transformer": "StandardScaler -> PCA(2D)",
        "description": "Median share of heavy commercial vehicles (2E–7E axles) relative to total flow",
    },
    {
        "name": "EXTRA_HEAVY_RATIO",
        "branch": "Clustering (PCA + K-Means)",
        "transformer": "StandardScaler -> PCA(2D)",
        "description": "Median share of 6-axle & 7-axle mega-trucks (freight corridor intensity indicator)",
    },
    {
        "name": "SEASONALITY_IDX",
        "branch": "Clustering (PCA + K-Means)",
        "transformer": "StandardScaler -> PCA(2D)",
        "description": "High-season (Jan, Feb, Jul, Dec) median flow divided by regular-month median flow",
    },
    {
        "name": "VOLATILITY_IQR",
        "branch": "Clustering (PCA + K-Means)",
        "transformer": "StandardScaler -> PCA(2D)",
        "description": "Interquartile dispersion ratio (Q75 - Q25) / Median measuring demand variability",
    },
    {
        "name": "MOM_PCT",
        "branch": "Anomaly (Isolation Forest)",
        "transformer": "StandardScaler -> IsolationForest",
        "description": "Causal month-over-month percentage change relative to LAG_1 (t - 1)",
    },
    {
        "name": "YOY_PCT",
        "branch": "Anomaly (Isolation Forest)",
        "transformer": "StandardScaler -> IsolationForest",
        "description": "Causal year-over-year seasonal change relative to LAG_12 (same month previous year)",
    },
    {
        "name": "DEV_FROM_TREND",
        "branch": "Anomaly (Isolation Forest)",
        "transformer": "StandardScaler -> IsolationForest",
        "description": "Causal relative deviation from trailing 12-month rolling median (strictly t - 1..t - 12)",
    },
    {
        "name": "HEAVY_SHIFT",
        "branch": "Anomaly (Isolation Forest)",
        "transformer": "StandardScaler -> IsolationForest",
        "description": "Shift in heavy commercial share vs. trailing 12-month median heavy share",
    },
]

ARCHETYPE_DEFINITIONS = {
    "coastal_seasonal": {
        "name_en": "Coastal Seasonal & Port Corridors",
        "name_es": "Corredores Costeros Estacionales y Portuarios",
        "color": "#d97706",
    },
    "heavy_trunk": {
        "name_en": "Heavy Freight Trunk Hubs",
        "name_es": "Ejes Troncales de Carga Pesada",
        "color": "#0d847d",
    },
    "regional_light": {
        "name_en": "Regional Light-Traffic Feeders",
        "name_es": "Rutas Regionales de Tráfico Ligero",
        "color": "#2bb5ad",
    },
    "interregional_mixed": {
        "name_en": "Inter-Regional Mixed Corridors",
        "name_es": "Corredores Mixtos Interregionales",
        "color": "#0284c7",
    },
    "secondary_agro": {
        "name_en": "Secondary Agro-Industrial Routes",
        "name_es": "Rutas Secundarias Agroindustriales",
        "color": "#7c3aed",
    },
    "tertiary_corridor": {
        "name_en": "Tertiary Local Corridors",
        "name_es": "Corredores Locales Terciarios",
        "color": "#059669",
    },
}


class AnalysisError(ValueError):
    """Raised for invalid analysis requests (mapped to HTTP 4xx)."""


def consolidate_raw_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and consolidate raw MTC toll CSV rows into unique (CODIGO_PEAJE, ANIO, MES) records."""
    df = raw_df.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    txt_cols = ["CODIGO_PEAJE", "NOMBRE_PEAJE", "DEPARTAMENTO", "ADMINIST"]
    for c in txt_cols:
        df[c] = df[c].astype(str).str.strip()

    for c in ["ANIO", "MES", "VEH_TOTAL", "VEH_LIGEROS_TOTAL", "VEH_PESADOS_TOTAL"]:
        if c in df.columns:
            cleaned = df[c].astype(str).str.replace(r"\s+", "", regex=True).str.replace(",", "", regex=False)
            df[c] = pd.to_numeric(cleaned, errors="coerce")

    if "VEH_EXTRA_PESADOS" in df.columns:
        cleaned = (
            df["VEH_EXTRA_PESADOS"].astype(str).str.replace(r"\s+", "", regex=True).str.replace(",", "", regex=False)
        )
        df["VEH_EXTRA_PESADOS"] = pd.to_numeric(cleaned, errors="coerce").fillna(0)
    else:
        p6 = (
            pd.to_numeric(
                df["VEH_PESADOS_6E"].astype(str).str.replace(r"\s+", "", regex=True), errors="coerce"
            ).fillna(0)
            if "VEH_PESADOS_6E" in df.columns
            else 0
        )
        p7 = (
            pd.to_numeric(
                df["VEH_PESADOS_7E"].astype(str).str.replace(r"\s+", "", regex=True), errors="coerce"
            ).fillna(0)
            if "VEH_PESADOS_7E" in df.columns
            else 0
        )
        df["VEH_EXTRA_PESADOS"] = p6 + p7

    df = df.dropna(subset=txt_cols + ["ANIO", "MES", "VEH_TOTAL"])
    df = df[(df["CODIGO_PEAJE"] != "") & (~df["CODIGO_PEAJE"].str.lower().isin(["nan", "none"]))]
    df = df[(df["ANIO"] >= 2014) & (df["MES"].between(1, 12))].copy()
    for c in ["VEH_LIGEROS_TOTAL", "VEH_PESADOS_TOTAL", "VEH_EXTRA_PESADOS"]:
        if c not in df.columns:
            df[c] = 0
        df[c] = df[c].fillna(0)

    df["ANIO"] = df["ANIO"].astype(int)
    df["MES"] = df["MES"].astype(int)

    df = (
        df.sort_values("VEH_TOTAL", ascending=False)
        .groupby(["CODIGO_PEAJE", "ANIO", "MES"], as_index=False)
        .agg(
            NOMBRE_PEAJE=("NOMBRE_PEAJE", "first"),
            DEPARTAMENTO=("DEPARTAMENTO", "first"),
            ADMINIST=("ADMINIST", "first"),
            VEH_LIGEROS_TOTAL=("VEH_LIGEROS_TOTAL", "sum"),
            VEH_PESADOS_TOTAL=("VEH_PESADOS_TOTAL", "sum"),
            VEH_EXTRA_PESADOS=("VEH_EXTRA_PESADOS", "sum"),
            VEH_TOTAL=("VEH_TOTAL", "sum"),
        )
    )
    for c in ["VEH_LIGEROS_TOTAL", "VEH_PESADOS_TOTAL", "VEH_EXTRA_PESADOS", "VEH_TOTAL"]:
        df[c] = df[c].round().astype(int)

    df["FECHA"] = pd.to_datetime(dict(year=df["ANIO"], month=df["MES"], day=1))
    df = df[HISTORY_COLUMNS].sort_values(["CODIGO_PEAJE", "FECHA"]).reset_index(drop=True)
    return df


def build_toll_profiles(history_df: pd.DataFrame) -> pd.DataFrame:
    """Build 5-dimensional operational profiles for all toll stations active in the latest period."""
    df = history_df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["FECHA"]):
        df["FECHA"] = pd.to_datetime(df["FECHA"])

    last_date = df["FECHA"].max()
    last_rows = df[(df["FECHA"] == last_date) & (df[TARGET] > 0)]
    active_codes = set(last_rows["CODIGO_PEAJE"])
    last_flow_map = last_rows.set_index("CODIGO_PEAJE")[TARGET].to_dict()

    act = df[(df["CODIGO_PEAJE"].isin(active_codes)) & (df[TARGET] > 0)].copy()
    if "VEH_PESADOS_TOTAL" not in act.columns:
        act["VEH_PESADOS_TOTAL"] = act[TARGET] * 0.35
    if "VEH_EXTRA_PESADOS" not in act.columns:
        act["VEH_EXTRA_PESADOS"] = act["VEH_PESADOS_TOTAL"] * 0.30

    act["HEAVY_SHARE"] = (act["VEH_PESADOS_TOTAL"] / act[TARGET].clip(lower=1)).clip(0.0, 1.0)
    act["EXTRA_HEAVY_SHARE"] = (act["VEH_EXTRA_PESADOS"] / act[TARGET].clip(lower=1)).clip(0.0, 1.0)
    act["IS_HIGH_SEASON"] = act["MES"].isin(HIGH_SEASON).astype(int)

    profiles = []
    for code, g in act.groupby("CODIGO_PEAJE"):
        g = g.sort_values("FECHA")
        rec = g[g["FECHA"] > last_date - pd.DateOffset(months=36)]
        if len(rec) < 12:
            rec = g
        med_flow = float(rec[TARGET].median())
        log_flow = float(np.log10(max(med_flow, 10.0)))
        heavy_ratio = float(rec["HEAVY_SHARE"].median())
        extra_heavy_ratio = float(rec["EXTRA_HEAVY_SHARE"].median())

        hs = rec[rec["IS_HIGH_SEASON"] == 1][TARGET].median()
        nhs = rec[rec["IS_HIGH_SEASON"] == 0][TARGET].median()
        seas_idx = float(np.clip((hs / nhs) if (pd.notna(hs) and pd.notna(nhs) and nhs > 0) else 1.0, 0.75, 1.65))
        vol_iqr = float(
            np.clip((rec[TARGET].quantile(0.75) - rec[TARGET].quantile(0.25)) / max(med_flow, 1.0), 0.0, 0.70)
        )

        profiles.append({
            "CODIGO_PEAJE": str(code),
            "NOMBRE_PEAJE": str(g["NOMBRE_PEAJE"].iloc[-1]),
            "DEPARTAMENTO": str(g["DEPARTAMENTO"].iloc[-1]),
            "ADMINIST": str(g["ADMINIST"].iloc[-1]),
            "MEDIAN_FLOW": int(round(med_flow)),
            "LAST_FLOW": int(last_flow_map.get(code, round(med_flow))),
            "LOG_FLOW": log_flow,
            "HEAVY_RATIO": heavy_ratio,
            "EXTRA_HEAVY_RATIO": extra_heavy_ratio,
            "SEASONALITY_IDX": seas_idx,
            "VOLATILITY_IQR": vol_iqr,
        })

    return pd.DataFrame(profiles).sort_values("CODIGO_PEAJE").reset_index(drop=True)


def build_cluster_catalog(
    profiles_df: pd.DataFrame,
    raw_labels: np.ndarray,
    X_pca: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[int, int]]:
    """Deterministically map raw cluster IDs to sorted cluster IDs and rich semantic archetypes."""
    unique_raw = sorted(set(int(lbl) for lbl in raw_labels if int(lbl) >= 0))
    if not unique_raw:
        unique_raw = [0]

    med_by_raw = {
        raw: float(profiles_df.loc[raw_labels == raw, "MEDIAN_FLOW"].median())
        for raw in unique_raw
    }
    ordered_raw = sorted(unique_raw, key=lambda r: med_by_raw[r], reverse=True)
    raw_to_clean = {raw: idx for idx, raw in enumerate(ordered_raw)}

    clean_labels = np.array([raw_to_clean.get(int(lbl), 0) for lbl in raw_labels], dtype=int)
    clean_ids = sorted(set(clean_labels.tolist()))

    df_tmp = profiles_df.copy()
    df_tmp["CLUSTER_ID"] = clean_labels
    df_tmp["PC1"] = X_pca[:, 0]
    df_tmp["PC2"] = X_pca[:, 1]

    unassigned = set(clean_ids)
    cid_to_key: dict[int, str] = {}

    if unassigned:
        seas_cid = max(unassigned, key=lambda c: float(df_tmp.loc[df_tmp.CLUSTER_ID == c, "SEASONALITY_IDX"].mean()))
        if float(df_tmp.loc[df_tmp.CLUSTER_ID == seas_cid, "SEASONALITY_IDX"].mean()) >= 1.22:
            cid_to_key[seas_cid] = "coastal_seasonal"
            unassigned.remove(seas_cid)

    if unassigned:
        trunk_cid = max(
            unassigned,
            key=lambda c: float(df_tmp.loc[df_tmp.CLUSTER_ID == c, "MEDIAN_FLOW"].mean())
            * (0.5 + float(df_tmp.loc[df_tmp.CLUSTER_ID == c, "HEAVY_RATIO"].mean())),
        )
        cid_to_key[trunk_cid] = "heavy_trunk"
        unassigned.remove(trunk_cid)

    if unassigned:
        light_cid = min(unassigned, key=lambda c: float(df_tmp.loc[df_tmp.CLUSTER_ID == c, "HEAVY_RATIO"].mean()))
        cid_to_key[light_cid] = "regional_light"
        unassigned.remove(light_cid)

    fallback_keys = ["interregional_mixed", "secondary_agro", "tertiary_corridor"]
    for cid in sorted(unassigned):
        key = fallback_keys.pop(0) if fallback_keys else "tertiary_corridor"
        cid_to_key[cid] = key

    catalog = []
    for cid in clean_ids:
        sub = df_tmp[df_tmp.CLUSTER_ID == cid].sort_values("MEDIAN_FLOW", ascending=False)
        key = cid_to_key[cid]
        meta = ARCHETYPE_DEFINITIONS[key]
        catalog.append({
            "cluster_id": int(cid),
            "cluster_key": key,
            "name_en": meta["name_en"],
            "name_es": meta["name_es"],
            "color": meta["color"],
            "count": int(len(sub)),
            "centroid_pc1": round(float(sub["PC1"].mean()), 4),
            "centroid_pc2": round(float(sub["PC2"].mean()), 4),
            "median_flow": int(round(sub["MEDIAN_FLOW"].median())),
            "avg_heavy_ratio_pct": round(float(sub["HEAVY_RATIO"].mean()) * 100, 1),
            "avg_extra_heavy_ratio_pct": round(float(sub["EXTRA_HEAVY_RATIO"].mean()) * 100, 1),
            "avg_seasonality_idx": round(float(sub["SEASONALITY_IDX"].mean()), 2),
            "avg_volatility_iqr": round(float(sub["VOLATILITY_IQR"].mean()), 3),
            "sample_tolls": sub["NOMBRE_PEAJE"].head(4).tolist(),
        })

    return clean_labels, catalog, raw_to_clean


def build_anomaly_features(history_df: pd.DataFrame, dropna_valid: bool = False) -> pd.DataFrame:
    """Build strictly causal multivariate temporal deviation features (zero future/cross-toll leakage)."""
    d = history_df[history_df[TARGET] > 0].copy()
    if not pd.api.types.is_datetime64_any_dtype(d["FECHA"]):
        d["FECHA"] = pd.to_datetime(d["FECHA"])
    d = d.sort_values(["CODIGO_PEAJE", "FECHA"]).reset_index(drop=True)

    if "VEH_PESADOS_TOTAL" not in d.columns:
        d["VEH_PESADOS_TOTAL"] = d[TARGET] * 0.35
    d["HEAVY_SHARE"] = (d["VEH_PESADOS_TOTAL"] / d[TARGET].clip(lower=1)).clip(0.0, 1.0)

    g_flow = d.groupby("CODIGO_PEAJE")[TARGET]
    g_heavy = d.groupby("CODIGO_PEAJE")["HEAVY_SHARE"]

    d["LAG_1"] = g_flow.shift(1)
    d["LAG_12"] = g_flow.shift(12)
    d["ROLL_MED_12"] = g_flow.transform(lambda s: s.shift(1).rolling(12, min_periods=3).median())
    d["ROLL_HEAVY_12"] = g_heavy.transform(lambda s: s.shift(1).rolling(12, min_periods=3).median())

    d["MOM_PCT"] = ((d[TARGET] - d["LAG_1"]) / d["LAG_1"].clip(lower=1)).clip(-1.0, 3.0)
    d["YOY_PCT"] = ((d[TARGET] - d["LAG_12"]) / d["LAG_12"].clip(lower=1)).clip(-1.0, 3.0)
    d["DEV_FROM_TREND"] = ((d[TARGET] - d["ROLL_MED_12"]) / d["ROLL_MED_12"].clip(lower=1)).clip(-1.0, 3.0)
    d["HEAVY_SHIFT"] = (d["HEAVY_SHARE"] - d["ROLL_HEAVY_12"]).clip(-1.0, 1.0)

    if dropna_valid:
        d = d.dropna(subset=["LAG_1", "LAG_12", "ROLL_MED_12", "ROLL_HEAVY_12"] + ANOMALY_FEATURES)
        d = d[(d[["LAG_1", "LAG_12", "ROLL_MED_12"]] > 0).all(axis=1)].reset_index(drop=True)
    return d


def _psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using reference-quantile bins."""
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 2 or len(cur) < 2:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _normalize_anomaly_scores(decision_values: np.ndarray, pos_scale: float, neg_scale: float) -> np.ndarray:
    """Map detector decision_function values (<0 anomaly, >=0 normal) smoothly into 0..100 (65.0 threshold)."""
    neg_df = -np.asarray(decision_values, dtype=float)
    out = np.empty_like(neg_df)
    anom_mask = neg_df > 0
    if np.any(anom_mask):
        scaled = 65.0 + 35.0 * (1.0 - np.exp(-neg_df[anom_mask] / max(pos_scale, 1e-4)))
        out[anom_mask] = np.clip(np.round(scaled, 1), 65.0, 100.0)
    norm_mask = ~anom_mask
    if np.any(norm_mask):
        scaled = 64.9 * np.exp(neg_df[norm_mask] / max(neg_scale, 1e-4))
        out[norm_mask] = np.clip(np.round(scaled, 1), 0.0, 64.9)
    return out


class UnsupervisedTollEngine:
    """Production inference engine for PCA+KMeans Clustering & IsolationForest Anomaly Detection."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        model_path = self.model_dir / "model.joblib"
        bundle = joblib.load(model_path)

        self.cluster_pipeline = bundle["cluster_pipeline"]
        self.anomaly_pipeline = bundle["anomaly_pipeline"]
        self.label_map: dict[int, int] = bundle["label_map"]
        self.cluster_catalog: list[dict[str, Any]] = bundle["cluster_catalog"]
        self.pos_scale: float = float(bundle.get("pos_scale", 0.08))
        self.neg_scale: float = float(bundle.get("neg_scale", 0.12))

        self.metadata = json.loads((self.model_dir / "metadata.json").read_text(encoding="utf-8"))
        h = pd.read_csv(self.model_dir / "history.csv", parse_dates=["FECHA"])
        self.history = h.sort_values(["CODIGO_PEAJE", "FECHA"]).reset_index(drop=True)
        self.last_period: pd.Timestamp = self.history["FECHA"].max()

        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.version = f"{self.metadata.get('model', 'UnsupervisedBundle')}-{digest[:8]}"
        self.trained_at = self.metadata.get("trained_at") or datetime.fromtimestamp(
            model_path.stat().st_mtime, tz=timezone.utc
        ).isoformat()

        # Pre-compute cluster coordinates & assignments for all active tolls
        self.profiles = build_toll_profiles(self.history)
        X_prof = self.profiles[PROFILE_FEATURES]
        X_scaled = self.cluster_pipeline.named_steps["scaler"].transform(X_prof)
        X_pca = self.cluster_pipeline.named_steps["pca"].transform(X_scaled)
        raw_labels = self.cluster_pipeline.named_steps["clusterer"].predict(X_pca)
        clean_labels = np.array([self.label_map.get(int(lbl), 0) for lbl in raw_labels], dtype=int)

        self.profiles["CLUSTER_ID"] = clean_labels
        self.profiles["PC1"] = np.round(X_pca[:, 0], 4)
        self.profiles["PC2"] = np.round(X_pca[:, 1], 4)
        self._cluster_by_id = {c["cluster_id"]: c for c in self.cluster_catalog}

        # Pre-compute scored historical anomaly panel
        panel = build_anomaly_features(self.history, dropna_valid=True)
        dec_vals = self.anomaly_pipeline.decision_function(panel[ANOMALY_FEATURES])
        preds = self.anomaly_pipeline.predict(panel[ANOMALY_FEATURES])
        panel["DECISION_VAL"] = dec_vals
        panel["IS_ANOMALY"] = preds == -1
        panel["ANOMALY_SCORE"] = _normalize_anomaly_scores(dec_vals, self.pos_scale, self.neg_scale)
        self.scored_panel = panel

        # Active catalog lookup keys (code & name, case-insensitive)
        self._by_key: dict[str, str] = {}
        for _, r in self.profiles.iterrows():
            self._by_key[str(r.CODIGO_PEAJE).lower()] = str(r.CODIGO_PEAJE)
            self._by_key[str(r.NOMBRE_PEAJE).lower()] = str(r.CODIGO_PEAJE)

        self._clusters_cache: dict | None = None
        self._model_info_cache: dict | None = None
        self._monitoring_cache: dict | None = None

    # ----------------------------------------------------------------- catalog
    def resolve(self, toll: str) -> str:
        code = self._by_key.get(str(toll).strip().lower())
        if code is None:
            raise AnalysisError(
                f"Toll '{toll}' not found among the {len(self.profiles)} active toll stations "
                f"(latest period {self.last_period:%Y-%m}). Use GET /tolls to list them."
            )
        return code

    def tolls(self) -> list[dict[str, Any]]:
        cut_12m = self.last_period - pd.DateOffset(months=11)
        out = []
        for _, r in self.profiles.sort_values("NOMBRE_PEAJE").iterrows():
            cid = int(r.CLUSTER_ID)
            cmeta = self._cluster_by_id[cid]
            sub = self.scored_panel[self.scored_panel.CODIGO_PEAJE == r.CODIGO_PEAJE]
            sub12 = sub[sub.FECHA >= cut_12m]
            out.append({
                "code": str(r.CODIGO_PEAJE),
                "name": str(r.NOMBRE_PEAJE),
                "department": str(r.DEPARTAMENTO),
                "operator": str(r.ADMINIST),
                "last_flow": int(r.LAST_FLOW),
                "median_flow": int(r.MEDIAN_FLOW),
                "heavy_ratio_pct": round(float(r.HEAVY_RATIO) * 100, 1),
                "extra_heavy_ratio_pct": round(float(r.EXTRA_HEAVY_RATIO) * 100, 1),
                "seasonality_idx": round(float(r.SEASONALITY_IDX), 2),
                "volatility_iqr": round(float(r.VOLATILITY_IQR), 3),
                "cluster_id": cid,
                "cluster_key": cmeta["cluster_key"],
                "cluster_name": cmeta["name_en"],
                "cluster_name_es": cmeta["name_es"],
                "cluster_color": cmeta["color"],
                "pc1": float(r.PC1),
                "pc2": float(r.PC2),
                "anomalies_12m": int(sub12["IS_ANOMALY"].sum()),
                "anomalies_total": int(sub["IS_ANOMALY"].sum()),
            })
        return out

    def clusters_overview(self) -> dict[str, Any]:
        if self._clusters_cache is not None:
            return self._clusters_cache

        pca = self.cluster_pipeline.named_steps["pca"]
        var_ratio = pca.explained_variance_ratio_
        loadings = []
        for idx, feat in enumerate(PROFILE_FEATURES):
            loadings.append({
                "feature": feat,
                "pc1": round(float(pca.components_[0, idx]), 3),
                "pc2": round(float(pca.components_[1, idx]), 3),
            })

        points = []
        for _, r in self.profiles.iterrows():
            cid = int(r.CLUSTER_ID)
            cmeta = self._cluster_by_id[cid]
            points.append({
                "code": str(r.CODIGO_PEAJE),
                "name": str(r.NOMBRE_PEAJE),
                "department": str(r.DEPARTAMENTO),
                "operator": str(r.ADMINIST),
                "cluster_id": cid,
                "cluster_key": cmeta["cluster_key"],
                "cluster_name": cmeta["name_en"],
                "cluster_name_es": cmeta["name_es"],
                "color": cmeta["color"],
                "pc1": float(r.PC1),
                "pc2": float(r.PC2),
                "median_flow": int(r.MEDIAN_FLOW),
                "heavy_ratio_pct": round(float(r.HEAVY_RATIO) * 100, 1),
                "seasonality_idx": round(float(r.SEASONALITY_IDX), 2),
            })

        self._clusters_cache = {
            "k": len(self.cluster_catalog),
            "algorithm": self.metadata.get("clustering", {}).get("algorithm", "PCA (2D) + KMeans"),
            "pca_explained_variance_pct": round(float(var_ratio.sum()) * 100, 2),
            "pca_components": [
                {"component": "PC1", "variance_pct": round(float(var_ratio[0]) * 100, 2)},
                {"component": "PC2", "variance_pct": round(float(var_ratio[1]) * 100, 2)},
            ],
            "pca_loadings": loadings,
            "clusters": self.cluster_catalog,
            "points": points,
        }
        return self._clusters_cache

    def _primary_driver(self, row_df: pd.DataFrame) -> tuple[str, dict[str, float]]:
        scaler = self.anomaly_pipeline.named_steps["scaler"]
        z = scaler.transform(row_df[ANOMALY_FEATURES])[0]
        z_map = {feat: round(float(val), 2) for feat, val in zip(ANOMALY_FEATURES, z)}
        driver = max(z_map, key=lambda k: abs(z_map[k]))
        return driver, z_map

    def toll_history(self, toll: str, months: int | None = None) -> dict[str, Any]:
        code = self.resolve(toll)
        prof = self.profiles[self.profiles.CODIGO_PEAJE == code].iloc[0]
        cmeta = self._cluster_by_id[int(prof.CLUSTER_ID)]

        raw_h = self.history[(self.history.CODIGO_PEAJE == code) & (self.history[TARGET] > 0)].sort_values("FECHA")
        scored_h = self.scored_panel[self.scored_panel.CODIGO_PEAJE == code].set_index("FECHA")

        if months:
            raw_h = raw_h[raw_h.FECHA > self.last_period - pd.DateOffset(months=months)]

        scaler = self.anomaly_pipeline.named_steps["scaler"]
        points = []

        for _, r in raw_h.iterrows():
            dt = r.FECHA
            light_v = int(r.VEH_LIGEROS_TOTAL) if "VEH_LIGEROS_TOTAL" in raw_h.columns else int(r[TARGET] * 0.65)
            heavy_v = int(r.VEH_PESADOS_TOTAL) if "VEH_PESADOS_TOTAL" in raw_h.columns else int(r[TARGET] * 0.35)
            tot_v = int(r[TARGET])
            heavy_pct = round((heavy_v / max(tot_v, 1)) * 100, 1)

            if dt in scored_h.index:
                sr = scored_h.loc[dt]
                is_anom = bool(sr["IS_ANOMALY"])
                score = float(sr["ANOMALY_SCORE"])
                roll_med = int(round(sr["ROLL_MED_12"]))
                yoy_pct = round(float(sr["YOY_PCT"]) * 100, 1)
                mom_pct = round(float(sr["MOM_PCT"]) * 100, 1)
                z = scaler.transform(pd.DataFrame([sr[ANOMALY_FEATURES].to_dict()])[ANOMALY_FEATURES])[0]
                driver = ANOMALY_FEATURES[int(np.argmax(np.abs(z)))]
            else:
                is_anom = False
                score = 0.0
                roll_med = tot_v
                yoy_pct = 0.0
                mom_pct = 0.0
                driver = "NONE"

            points.append({
                "period": f"{dt:%Y-%m}",
                "flow": tot_v,
                "light_flow": light_v,
                "heavy_flow": heavy_v,
                "heavy_pct": heavy_pct,
                "rolling_median": roll_med,
                "is_anomaly": is_anom,
                "anomaly_score": score,
                "anomaly_flow": tot_v if is_anom else None,
                "yoy_pct": yoy_pct,
                "mom_pct": mom_pct,
                "primary_driver": driver,
            })

        all_anoms = []
        for dt, sr in scored_h[scored_h["IS_ANOMALY"]].sort_index(ascending=False).iterrows():
            z = scaler.transform(pd.DataFrame([sr[ANOMALY_FEATURES].to_dict()])[ANOMALY_FEATURES])[0]
            driver = ANOMALY_FEATURES[int(np.argmax(np.abs(z)))]
            all_anoms.append({
                "period": f"{dt:%Y-%m}",
                "flow": int(sr[TARGET]),
                "rolling_median": int(round(sr["ROLL_MED_12"])),
                "anomaly_score": float(sr["ANOMALY_SCORE"]),
                "yoy_pct": round(float(sr["YOY_PCT"]) * 100, 1),
                "mom_pct": round(float(sr["MOM_PCT"]) * 100, 1),
                "heavy_shift_pct": round(float(sr["HEAVY_SHIFT"]) * 100, 1),
                "primary_driver": driver,
            })

        season = (
            self.history[(self.history.CODIGO_PEAJE == code) & (self.history[TARGET] > 0)]
            .groupby("MES")[TARGET]
            .mean()
            .reindex(range(1, 13))
            .fillna(0)
        )
        return {
            "code": code,
            "name": str(prof.NOMBRE_PEAJE),
            "department": str(prof.DEPARTAMENTO),
            "operator": str(prof.ADMINIST),
            "cluster": {
                "cluster_id": int(prof.CLUSTER_ID),
                "cluster_key": cmeta["cluster_key"],
                "cluster_name": cmeta["name_en"],
                "cluster_name_es": cmeta["name_es"],
                "color": cmeta["color"],
            },
            "points": points,
            "anomalies": all_anoms,
            "seasonality": [{"month": int(m), "avg_flow": int(v)} for m, v in season.items()],
        }

    # ------------------------------------------------- unsupervised inference
    def analyze(
        self,
        toll: str,
        year: int = 2026,
        month: int = 3,
        custom_flow: int | None = None,
        custom_heavy_pct: float | None = None,
    ) -> dict[str, Any]:
        if not (2014 <= int(year) <= 2030) or not (1 <= int(month) <= 12):
            raise AnalysisError(f"Invalid target period {year}-{month:02d}.")

        code = self.resolve(toll)
        target = pd.Timestamp(int(year), int(month), 1)
        prof = self.profiles[self.profiles.CODIGO_PEAJE == code].iloc[0]
        cmeta = self._cluster_by_id[int(prof.CLUSTER_ID)]

        toll_hist = self.history[(self.history.CODIGO_PEAJE == code) & (self.history[TARGET] > 0)].sort_values("FECHA")
        last_obs_row = toll_hist.iloc[-1]

        use_historical = (custom_flow is None) and (custom_heavy_pct is None)
        scored_match = self.scored_panel[
            (self.scored_panel.CODIGO_PEAJE == code) & (self.scored_panel.FECHA == target)
        ]

        if use_historical and not scored_match.empty:
            mode = "historical"
            row = scored_match.iloc[[0]].copy()
            eval_flow = int(row[TARGET].iloc[0])
            heavy_flow = int(row["VEH_PESADOS_TOTAL"].iloc[0])
            light_flow = (
                int(row["VEH_LIGEROS_TOTAL"].iloc[0])
                if "VEH_LIGEROS_TOTAL" in row.columns
                else max(0, eval_flow - heavy_flow)
            )
            heavy_share_pct = round(float(row["HEAVY_SHARE"].iloc[0]) * 100, 1)
            lag_12_val = int(round(row["LAG_12"].iloc[0]))
            roll_med = int(round(row["ROLL_MED_12"].iloc[0]))
        elif use_historical and target <= self.last_period:
            raise AnalysisError(
                f"Insufficient prior 12-month history for {prof.NOMBRE_PEAJE} in {target:%Y-%m} "
                f"to compute causal LAG_12 and ROLL_MED_12 deviation features."
            )
        else:
            mode = "simulation"
            prior = toll_hist[toll_hist.FECHA < target].copy()
            if len(prior) < 13:
                prior = toll_hist.copy()
            lag1_row = prior.iloc[-1]
            lag12_candidates = prior[prior.MES == int(month)]
            default_flow = (
                int(round(lag12_candidates[TARGET].tail(2).mean()))
                if not lag12_candidates.empty
                else int(prof.MEDIAN_FLOW)
            )

            eval_flow = max(0, int(custom_flow) if custom_flow is not None else default_flow)
            default_heavy_pct = round(float(prof.HEAVY_RATIO) * 100, 1)
            heavy_pct = max(
                0.0,
                min(100.0, float(custom_heavy_pct) if custom_heavy_pct is not None else default_heavy_pct),
            )

            heavy_flow = int(round(eval_flow * (heavy_pct / 100.0)))
            light_flow = max(0, eval_flow - heavy_flow)
            heavy_share_pct = round(heavy_pct, 1)

            sim_row = {
                "CODIGO_PEAJE": code,
                "ANIO": int(year),
                "MES": int(month),
                "NOMBRE_PEAJE": str(prof.NOMBRE_PEAJE),
                "DEPARTAMENTO": str(prof.DEPARTAMENTO),
                "ADMINIST": str(prof.ADMINIST),
                "VEH_LIGEROS_TOTAL": light_flow,
                "VEH_PESADOS_TOTAL": heavy_flow,
                "VEH_EXTRA_PESADOS": int(round(heavy_flow * 0.35)),
                "VEH_TOTAL": max(1, eval_flow),
                "FECHA": target,
            }
            if target <= prior.FECHA.max():
                prior = prior[prior.FECHA < target]
            sim_df = pd.concat([prior[HISTORY_COLUMNS], pd.DataFrame([sim_row])], ignore_index=True)
            feats_df = build_anomaly_features(sim_df, dropna_valid=False)
            row = feats_df.iloc[[-1]].copy()
            for col, fallback in [
                ("LAG_1", float(lag1_row[TARGET])),
                ("LAG_12", float(default_flow)),
                ("ROLL_MED_12", float(prof.MEDIAN_FLOW)),
                ("ROLL_HEAVY_12", float(prof.HEAVY_RATIO)),
            ]:
                if pd.isna(row[col].iloc[0]) or row[col].iloc[0] <= 0:
                    row[col] = fallback
            row["MOM_PCT"] = ((eval_flow - row["LAG_1"]) / row["LAG_1"].clip(lower=1)).clip(-1.0, 3.0)
            row["YOY_PCT"] = ((eval_flow - row["LAG_12"]) / row["LAG_12"].clip(lower=1)).clip(-1.0, 3.0)
            row["DEV_FROM_TREND"] = ((eval_flow - row["ROLL_MED_12"]) / row["ROLL_MED_12"].clip(lower=1)).clip(-1.0, 3.0)
            row["HEAVY_SHIFT"] = ((heavy_pct / 100.0) - row["ROLL_HEAVY_12"]).clip(-1.0, 1.0)
            lag_12_val = int(round(row["LAG_12"].iloc[0]))
            roll_med = int(round(row["ROLL_MED_12"].iloc[0]))

        dec_val = float(self.anomaly_pipeline.decision_function(row[ANOMALY_FEATURES])[0])
        is_anom = bool(int(self.anomaly_pipeline.predict(row[ANOMALY_FEATURES])[0]) == -1)
        anom_score = float(_normalize_anomaly_scores(np.array([dec_val]), self.pos_scale, self.neg_scale)[0])
        anom_status = "anomaly" if is_anom else ("watch" if anom_score >= 50.0 else "normal")
        primary_driver, zscores = self._primary_driver(row)

        pc1, pc2 = float(prof.PC1), float(prof.PC2)
        dist_center = math.hypot(pc1 - cmeta["centroid_pc1"], pc2 - cmeta["centroid_pc2"])
        peers_df = self.profiles[self.profiles.CODIGO_PEAJE != code].copy()
        peers_df["DIST"] = np.hypot(peers_df["PC1"] - pc1, peers_df["PC2"] - pc2)
        peers = []
        for _, pr in peers_df.nsmallest(5, "DIST").iterrows():
            pcmeta = self._cluster_by_id[int(pr.CLUSTER_ID)]
            peers.append({
                "code": str(pr.CODIGO_PEAJE),
                "name": str(pr.NOMBRE_PEAJE),
                "department": str(pr.DEPARTAMENTO),
                "cluster_id": int(pr.CLUSTER_ID),
                "cluster_name": pcmeta["name_en"],
                "cluster_name_es": pcmeta["name_es"],
                "color": pcmeta["color"],
                "distance": round(float(pr.DIST), 3),
                "median_flow": int(pr.MEDIAN_FLOW),
                "heavy_ratio_pct": round(float(pr.HEAVY_RATIO) * 100, 1),
            })

        profile_vec = {k: round(float(prof[k]), 4) for k in PROFILE_FEATURES}
        anomaly_vec = {k: round(float(row[k].iloc[0]), 4) for k in ANOMALY_FEATURES}

        return {
            "toll_code": code,
            "toll_name": str(prof.NOMBRE_PEAJE),
            "department": str(prof.DEPARTAMENTO),
            "operator": str(prof.ADMINIST),
            "period": f"{target:%Y-%m}",
            "mode": mode,
            "type": mode,
            "evaluated_flow": eval_flow,
            "predicted_flow": eval_flow,
            "light_flow": light_flow,
            "heavy_flow": heavy_flow,
            "heavy_share_pct": heavy_share_pct,
            "rolling_median_12m": roll_med,
            "same_month_last_year": lag_12_val,
            "last_observed_flow": int(last_obs_row[TARGET]),
            "last_observed_period": f"{self.last_period:%Y-%m}",
            "is_anomaly": is_anom,
            "anomaly_status": anom_status,
            "anomaly_score": anom_score,
            "primary_driver": primary_driver,
            "anomaly": {
                "is_anomaly": is_anom,
                "status": anom_status,
                "anomaly_score": anom_score,
                "decision_value": round(dec_val, 4),
                "mom_pct": round(float(row["MOM_PCT"].iloc[0]) * 100, 1),
                "yoy_pct": round(float(row["YOY_PCT"].iloc[0]) * 100, 1),
                "dev_from_trend_pct": round(float(row["DEV_FROM_TREND"].iloc[0]) * 100, 1),
                "heavy_shift_pct": round(float(row["HEAVY_SHIFT"].iloc[0]) * 100, 1),
                "primary_driver": primary_driver,
                "feature_zscores": zscores,
            },
            "cluster": {
                "cluster_id": int(prof.CLUSTER_ID),
                "cluster_key": cmeta["cluster_key"],
                "cluster_name": cmeta["name_en"],
                "cluster_name_es": cmeta["name_es"],
                "color": cmeta["color"],
                "pc1": pc1,
                "pc2": pc2,
                "centroid_distance": round(dist_center, 3),
                "cluster_median_flow": cmeta["median_flow"],
                "cluster_heavy_pct": cmeta["avg_heavy_ratio_pct"],
                "cluster_seasonality_idx": cmeta["avg_seasonality_idx"],
            },
            "peer_tolls": peers,
            "profile_input": profile_vec,
            "anomaly_input": anomaly_vec,
            "model_input": {
                **profile_vec,
                **anomaly_vec,
                "CODIGO_PEAJE": code,
                "DEPARTAMENTO": str(prof.DEPARTAMENTO),
                "ADMINIST": str(prof.ADMINIST),
            },
            "model_version": self.version,
        }

    def predict(self, toll: str, year: int, month: int) -> dict[str, Any]:
        """Backward-compatible alias delegating to analyze()."""
        return self.analyze(toll, year, month)

    # ---------------------------------------------------------------- metadata
    def model_info(self) -> dict[str, Any]:
        if self._model_info_cache is not None:
            return self._model_info_cache

        m = self.metadata
        cov = self.clusters_overview()
        eval_cut = self.scored_panel.FECHA.max() - pd.DateOffset(months=11)
        base_panel = self.scored_panel[self.scored_panel.FECHA < eval_cut]
        eval_panel = self.scored_panel[self.scored_panel.FECHA >= eval_cut]

        self._model_info_cache = {
            "model_name": m.get("model", "UnsupervisedBundle"),
            "algorithm": m.get("algorithm", "PCA (2D) + K-Means (k=4) & IsolationForest"),
            "version": self.version,
            "trained_at": self.trained_at,
            "last_data_period": m.get("last_period", f"{self.last_period:%Y-%m-%d}"),
            "metrics": {
                **m.get("clustering", {}).get("metrics", {}),
                **m.get("anomaly", {}).get("metrics", {}),
            },
            "clustering_benchmarks": m.get("clustering", {}).get("benchmarks", []),
            "anomaly_benchmarks": m.get("anomaly", {}).get("benchmarks", []),
            "best_params": m.get("best_params", {}),
            "pca_explained_variance_pct": cov["pca_explained_variance_pct"],
            "pca_components": cov["pca_components"],
            "pca_loadings": cov["pca_loadings"],
            "clusters": cov["clusters"],
            "pca_scatter": cov["points"],
            "features": FEATURE_DOCS,
            "dataset": {
                "source": "MTC / Provías Nacional — Unsupervised Toll Clustering & Anomaly Discovery (2014–2026+)",
                "rows_raw": int(len(self.history)),
                "rows_modeled": int(len(self.scored_panel)),
                "baseline_rows": int(len(base_panel)),
                "eval_rows": int(len(eval_panel)),
                "eval_from": f"{eval_panel.FECHA.min():%Y-%m}",
                "eval_to": f"{eval_panel.FECHA.max():%Y-%m}",
                "eval_months": int(eval_panel.FECHA.dt.to_period("M").nunique()),
                "tolls_total": int(self.history.CODIGO_PEAJE.nunique()),
                "tolls_active": int(len(self.profiles)),
                "departments": int(self.history.DEPARTAMENTO.nunique()),
                "from": f"{self.history.FECHA.min():%Y-%m}",
                "to": f"{self.last_period:%Y-%m}",
            },
            "validation": (
                f"Unsupervised dual pipeline: {len(self.profiles)} active tolls clustered in 2D PCA space "
                f"({cov['pca_explained_variance_pct']}% variance); {len(self.scored_panel):,} causal toll-months "
                f"scored by IsolationForest with last-12-months stability evaluation "
                f"({eval_panel.FECHA.min():%b %Y} – {eval_panel.FECHA.max():%b %Y})"
            ),
        }
        return self._model_info_cache

    # -------------------------------------------------------------- monitoring
    def monitoring(self) -> dict[str, Any]:
        """Data drift (PSI across unsupervised features & anomaly scores) + recent 12M anomaly telemetry."""
        if self._monitoring_cache is not None:
            return self._monitoring_cache

        panel = self.scored_panel
        cut = panel.FECHA.max() - pd.DateOffset(months=11)
        ref = panel[panel.FECHA < cut]
        cur = panel[panel.FECHA >= cut]
        ref_recent = ref[ref.FECHA >= cut - pd.DateOffset(months=24)]

        drift = []
        for col in MONITORING_FEATURES:
            v = _psi(ref_recent[col].to_numpy(float), cur[col].to_numpy(float))
            status = "stable" if v < 0.10 else "moderate" if v < 0.25 else "drift"
            ref_m = float(ref_recent[col].mean())
            cur_m = float(cur[col].mean())
            if col in ("HEAVY_SHARE", "MOM_PCT", "YOY_PCT", "DEV_FROM_TREND"):
                ref_disp, cur_disp, unit = round(ref_m * 100, 2), round(cur_m * 100, 2), "%"
            elif col == "ANOMALY_SCORE":
                ref_disp, cur_disp, unit = round(ref_m, 2), round(cur_m, 2), "pts"
            else:
                ref_disp, cur_disp, unit = round(ref_m), round(cur_m), "veh"

            drift.append({
                "feature": col,
                "psi": round(v, 4),
                "status": status,
                "ref_mean": ref_disp,
                "cur_mean": cur_disp,
                "unit": unit,
                "shift_pct": round(((cur_m - ref_m) / abs(ref_m)) * 100, 2) if abs(ref_m) > 1e-6 else 0.0,
            })

        monthly = []
        for d, g in cur.groupby("FECHA"):
            n_anom = int(g["IS_ANOMALY"].sum())
            rate = (n_anom / max(len(g), 1)) * 100.0
            monthly.append({
                "period": f"{d:%Y-%m}",
                "total_flow": int(g[TARGET].sum()),
                "active_tolls": int(len(g)),
                "anomalies_count": n_anom,
                "anomaly_rate_pct": round(rate, 2),
                "mean_anomaly_score": round(float(g["ANOMALY_SCORE"].mean()), 1),
            })

        recent_rate = float(cur["IS_ANOMALY"].mean() * 100.0)
        ref_rate = float(self.metadata.get("anomaly", {}).get("metrics", {}).get("anomaly_rate_pct", 4.0))
        months_old = max(
            0,
            (pd.Timestamp.now().year - self.last_period.year) * 12 + pd.Timestamp.now().month - self.last_period.month,
        )

        n_drift = sum(d["status"] == "drift" for d in drift)
        rate_status = "ok" if recent_rate <= max(10.0, ref_rate * 2.5) else "elevated"
        fresh_status = "ok" if months_old <= 8 else "stale"
        overall = "healthy" if (n_drift == 0 and rate_status == "ok") else "attention"

        self._monitoring_cache = {
            "overall_status": overall,
            "retrain_recommended": bool(n_drift > 0 or rate_status != "ok" or fresh_status != "ok"),
            "drift": drift,
            "drift_thresholds": {"stable": 0.10, "moderate": 0.25},
            "performance": {
                "recent_anomaly_rate_pct": round(recent_rate, 2),
                "reference_anomaly_rate_pct": round(ref_rate, 2),
                "silhouette_score": round(
                    float(self.metadata.get("clustering", {}).get("metrics", {}).get("silhouette_score", 0.0)), 4
                ),
                "status": rate_status,
                "monthly": monthly,
            },
            "data_freshness": {
                "last_period": f"{self.last_period:%Y-%m}",
                "months_since": int(months_old),
                "status": fresh_status,
            },
        }
        return self._monitoring_cache
