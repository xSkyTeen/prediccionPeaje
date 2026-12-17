"""Automated Unsupervised MLOps Training, Optimization & Quality Gate Pipeline (scripts/train_and_evaluate.py).

1. Loads & consolidates MTC / Provías Nacional toll records (`data/raw/peajes_2014_2026.csv` or `artifacts/history.csv`).
2. Stage 1 — Operational Toll Clustering:
   Builds 5 station-level structural features, projects via PCA (2D), benchmarks K-Means (k=3..6),
   Agglomerative Clustering, Gaussian Mixture, and DBSCAN on Silhouette, Calinski-Harabasz, and Davies-Bouldin.
3. Stage 2 — Multivariate Temporal Anomaly Detection:
   Builds 4 causal deviation features (zero future/cross-toll leakage), benchmarks IsolationForest configs
   vs. LocalOutlierFactor and EllipticEnvelope on Separation Ratio, COVID-19 Apr-2020 Disruption Recall,
   and Last-12-Months Anomaly Rate Stability.
4. Enforces Unsupervised MLOps Quality Gate before promoting artifacts to `artifacts/`.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from api.unsupervised import (
    ANOMALY_FEATURES,
    FEATURES,
    PROFILE_FEATURES,
    TARGET,
    _normalize_anomaly_scores,
    build_anomaly_features,
    build_cluster_catalog,
    build_toll_profiles,
    consolidate_raw_dataframe,
)

RAW_CSV = ROOT / "data" / "raw" / "peajes_2014_2026.csv"
ARTIFACTS_DIR = ROOT / "artifacts"

MIN_SILHOUETTE = 0.30
MAX_DAVIES_BOULDIN = 1.25
MIN_SEPARATION_RATIO = 1.15
MIN_ANOMALY_RATE_PCT = 1.0
MAX_ANOMALY_RATE_PCT = 10.0


class QualityGateError(RuntimeError):
    """Raised when the trained unsupervised bundle fails the MLOps Quality Gate."""


def _evaluate_clustering(X_pca: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    mask = labels != -1
    X_valid, y_valid = X_pca[mask], labels[mask]
    n_clusters = len(set(y_valid.tolist()))
    if n_clusters < 2 or len(y_valid) <= n_clusters:
        return 0.0, 99.0, 0.0
    sil = float(silhouette_score(X_valid, y_valid))
    db = float(davies_bouldin_score(X_valid, y_valid))
    ch = float(calinski_harabasz_score(X_valid, y_valid))
    return sil, db, ch


def train_unsupervised_models(
    model_dir: Path = ARTIFACTS_DIR,
    from_raw: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train, benchmark, gate-check, and save the unsupervised model bundle."""
    model_dir = Path(model_dir)
    history_path = model_dir / "history.csv"

    if from_raw:
        if not RAW_CSV.exists():
            raise FileNotFoundError(f"Raw dataset not found at {RAW_CSV}")
        raw = pd.read_csv(RAW_CSV, sep=";", encoding="latin-1", dtype=str)
        df = consolidate_raw_dataframe(raw)
    else:
        if not history_path.exists():
            raise FileNotFoundError(f"Consolidated dataset not found at {history_path}")
        df = pd.read_csv(history_path, parse_dates=["FECHA"])
        df = df.sort_values(["CODIGO_PEAJE", "FECHA"]).reset_index(drop=True)

    last_date = df["FECHA"].max()
    if verbose:
        print("=" * 76)
        print("UNSUPERVISED MLOPS TRAINING & OPTIMIZATION — TOLL FLOW PERU")
        print("=" * 76)
        print(f"Dataset: {len(df):,} rows | Period: {df['FECHA'].min():%Y-%m} -> {last_date:%Y-%m}")

    # ------------------------------------------------------------------
    # Stage 1: Operational Toll Clustering (PCA 2D + Clustering Benchmarks)
    # ------------------------------------------------------------------
    profiles = build_toll_profiles(df)
    profile_scaler = StandardScaler()
    X_prof_scaled = profile_scaler.fit_transform(profiles[PROFILE_FEATURES])

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_prof_scaled)
    pca_var_pct = round(float(pca.explained_variance_ratio_.sum()) * 100, 2)

    cluster_candidates = [
        ("KMeans (k=3)", True, KMeans(n_clusters=3, n_init=30, random_state=42), 3),
        ("KMeans (k=4)", True, KMeans(n_clusters=4, n_init=30, random_state=42), 4),
        ("KMeans (k=5)", True, KMeans(n_clusters=5, n_init=30, random_state=42), 5),
        ("KMeans (k=6)", True, KMeans(n_clusters=6, n_init=30, random_state=42), 6),
        ("Agglomerative Ward (k=4)", False, AgglomerativeClustering(n_clusters=4, linkage="ward"), 4),
        ("GaussianMixture (k=4)", True, GaussianMixture(n_components=4, covariance_type="full", random_state=42), 4),
        ("DBSCAN (eps=0.65)", False, DBSCAN(eps=0.65, min_samples=3), None),
    ]

    clustering_benchmarks = []
    fitted_clusterers: dict[str, tuple[Any, np.ndarray]] = {}

    if verbose:
        print(f"\n[Stage 1] PCA 2D Explained Variance: {pca_var_pct:.2f}% | Active Tolls: {len(profiles)}")

    for name, predictable, est, k_val in cluster_candidates:
        if hasattr(est, "fit_predict"):
            raw_lbls = est.fit_predict(X_pca)
        else:
            est.fit(X_pca)
            raw_lbls = est.predict(X_pca)

        sil, db, ch = _evaluate_clustering(X_pca, raw_lbls)
        non_noise = raw_lbls[raw_lbls >= 0]
        k_found = int(len(set(non_noise.tolist())))
        min_size = int(np.min(np.bincount(non_noise))) if k_found > 0 else 0

        clustering_benchmarks.append({
            "model": name,
            "selected": False,
            "predictable": predictable,
            "k": k_found,
            "min_cluster_size": min_size,
            "silhouette_score": round(sil, 4),
            "davies_bouldin_index": round(db, 4),
            "calinski_harabasz_index": round(ch, 2),
        })
        fitted_clusterers[name] = (est, raw_lbls)
        if verbose:
            print(f"  - {name:26s} | Sil: {sil:.4f} | DB: {db:.4f} | CH: {ch:5.1f} | min_size={min_size}")

    eligible_c = [
        b
        for b in clustering_benchmarks
        if b["predictable"] and b["k"] >= 4 and b["min_cluster_size"] >= 4 and b["silhouette_score"] >= 0.34
    ]
    if not eligible_c:
        eligible_c = [b for b in clustering_benchmarks if b["predictable"] and b["k"] >= 3]

    champ_c_bench = max(eligible_c, key=lambda b: (b["calinski_harabasz_index"], b["silhouette_score"]))
    champ_c_bench["selected"] = True
    champ_c_name = champ_c_bench["model"]
    champ_clusterer, champ_raw_lbls = fitted_clusterers[champ_c_name]

    clean_labels, cluster_catalog, label_map = build_cluster_catalog(profiles, champ_raw_lbls, X_pca)
    cluster_pipeline = Pipeline([
        ("scaler", profile_scaler),
        ("pca", pca),
        ("clusterer", champ_clusterer),
    ])

    # ------------------------------------------------------------------
    # Stage 2: Multivariate Temporal Anomaly Detection
    # ------------------------------------------------------------------
    panel = build_anomaly_features(df, dropna_valid=True)
    cut_12m = panel["FECHA"].max() - pd.DateOffset(months=11)
    eval_mask = (panel["FECHA"] >= cut_12m).to_numpy()
    covid_mask = (panel["FECHA"] == pd.Timestamp("2020-04-01")).to_numpy()

    anomaly_candidates = [
        ("IsolationForest (n=200, c=0.04)", IsolationForest(n_estimators=200, contamination=0.04, random_state=42)),
        ("IsolationForest (n=150, c=0.03)", IsolationForest(n_estimators=150, contamination=0.03, random_state=42)),
        ("IsolationForest (n=250, c=0.05)", IsolationForest(n_estimators=250, contamination=0.05, random_state=42)),
        ("LocalOutlierFactor (k=25, c=0.04)", LocalOutlierFactor(n_neighbors=25, contamination=0.04, novelty=True)),
        ("EllipticEnvelope (c=0.04)", EllipticEnvelope(contamination=0.04, support_fraction=0.85, random_state=42)),
    ]

    anomaly_benchmarks = []
    fitted_detectors: dict[str, tuple[Pipeline, float, float, dict[str, Any]]] = {}

    if verbose:
        print(f"\n[Stage 2] Causal Anomaly Panel: {len(panel):,} rows | 12M Eval Window: {panel.loc[eval_mask, 'FECHA'].min():%Y-%m} -> {panel['FECHA'].max():%Y-%m}")

    for name, det in anomaly_candidates:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("detector", det),
        ])
        pipe.fit(panel[ANOMALY_FEATURES])
        preds = pipe.predict(panel[ANOMALY_FEATURES])
        dec_vals = pipe.decision_function(panel[ANOMALY_FEATURES])

        is_anom = preds == -1
        pos_vals = -dec_vals[is_anom]
        norm_vals = dec_vals[~is_anom]
        pos_scale = float(np.percentile(pos_vals, 75)) if len(pos_vals) > 0 else 0.08
        neg_scale = float(np.median(norm_vals)) if len(norm_vals) > 0 else 0.12
        scores = _normalize_anomaly_scores(dec_vals, pos_scale, neg_scale)

        mean_anom = float(scores[is_anom].mean()) if np.any(is_anom) else 65.0
        mean_norm = float(scores[~is_anom].mean()) if np.any(~is_anom) else 20.0
        sep_ratio = mean_anom / max(mean_norm, 1.0)
        anom_rate = float(is_anom.mean() * 100.0)
        rec_12m_rate = float(is_anom[eval_mask].mean() * 100.0)
        covid_rec = float(is_anom[covid_mask].mean() * 100.0) if np.any(covid_mask) else 0.0

        bench_entry = {
            "model": name,
            "selected": False,
            "anomaly_rate_pct": round(anom_rate, 2),
            "recent_12m_anomaly_rate_pct": round(rec_12m_rate, 2),
            "separation_ratio": round(sep_ratio, 2),
            "mean_anomaly_score": round(mean_anom, 1),
            "mean_normal_score": round(mean_norm, 1),
            "covid_apr2020_recall_pct": round(covid_rec, 1),
            "anomalies_count": int(is_anom.sum()),
        }
        anomaly_benchmarks.append(bench_entry)
        fitted_detectors[name] = (pipe, pos_scale, neg_scale, bench_entry)
        if verbose:
            print(
                f"  - {name:34s} | Rate: {anom_rate:4.2f}% | 12M Rate: {rec_12m_rate:4.2f}% | "
                f"SepRatio: {sep_ratio:.2f}x | Apr-2020 Recall: {covid_rec:.1f}%"
            )

    eligible_a = [
        b
        for b in anomaly_benchmarks
        if "IsolationForest" in b["model"]
        and MIN_ANOMALY_RATE_PCT <= b["recent_12m_anomaly_rate_pct"] <= MAX_ANOMALY_RATE_PCT
    ]
    if not eligible_a:
        eligible_a = [b for b in anomaly_benchmarks if "IsolationForest" in b["model"]]

    # Prefer balanced contamination=0.04 if inside bounds, else highest separation + covid recall
    champ_a_bench = max(
        eligible_a,
        key=lambda b: (1 if "c=0.04" in b["model"] else 0, b["covid_apr2020_recall_pct"], b["separation_ratio"]),
    )
    champ_a_bench["selected"] = True
    champ_a_name = champ_a_bench["model"]
    anomaly_pipeline, pos_scale, neg_scale, _ = fitted_detectors[champ_a_name]

    # ------------------------------------------------------------------
    # Stage 3: Unsupervised MLOps Quality Gate
    # ------------------------------------------------------------------
    sil_val = champ_c_bench["silhouette_score"]
    db_val = champ_c_bench["davies_bouldin_index"]
    sep_val = champ_a_bench["separation_ratio"]
    rate_val = champ_a_bench["anomaly_rate_pct"]

    gate_ok = (
        sil_val >= MIN_SILHOUETTE
        and db_val <= MAX_DAVIES_BOULDIN
        and sep_val >= MIN_SEPARATION_RATIO
        and MIN_ANOMALY_RATE_PCT <= rate_val <= MAX_ANOMALY_RATE_PCT
    )
    if verbose:
        print("\n" + "-" * 76)
        print(f"Champion Clustering : {champ_c_name} | Silhouette={sil_val:.4f} (>={MIN_SILHOUETTE}), DB={db_val:.4f} (<={MAX_DAVIES_BOULDIN})")
        print(f"Champion Anomaly    : {champ_a_name} | SepRatio={sep_val:.2f}x (>={MIN_SEPARATION_RATIO}), Rate={rate_val:.2f}%")

    if not gate_ok:
        raise QualityGateError(
            f"Unsupervised Quality Gate FAILED: Sil={sil_val:.4f}, DB={db_val:.4f}, "
            f"SepRatio={sep_val:.2f}, Rate={rate_val:.2f}%"
        )

    # ------------------------------------------------------------------
    # Stage 4: Serialize & Promote Production Bundle
    # ------------------------------------------------------------------
    model_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "cluster_pipeline": cluster_pipeline,
        "anomaly_pipeline": anomaly_pipeline,
        "label_map": label_map,
        "cluster_catalog": cluster_catalog,
        "pos_scale": pos_scale,
        "neg_scale": neg_scale,
        "profile_features": PROFILE_FEATURES,
        "anomaly_features": ANOMALY_FEATURES,
    }
    joblib.dump(bundle, model_dir / "model.joblib")
    df.to_csv(history_path, index=False)

    cluster_params = champ_clusterer.get_params() if hasattr(champ_clusterer, "get_params") else {}
    anom_params = anomaly_pipeline.named_steps["detector"].get_params()

    metadata = {
        "model": "UnsupervisedBundle",
        "algorithm": f"{champ_c_name} + {champ_a_name}",
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "features": FEATURES,
        "profile_features": PROFILE_FEATURES,
        "anomaly_features": ANOMALY_FEATURES,
        "target": TARGET,
        "best_params": {
            "pca_n_components": 2,
            "pca_explained_variance_pct": pca_var_pct,
            "cluster_k": champ_c_bench["k"],
            "cluster_n_init": cluster_params.get("n_init", 30),
            "iforest_n_estimators": anom_params.get("n_estimators", 200),
            "iforest_contamination": anom_params.get("contamination", 0.04),
            "eval_window_months": int(panel.loc[eval_mask, "FECHA"].dt.to_period("M").nunique()),
        },
        "clustering": {
            "algorithm": f"PCA (2D) + {champ_c_name}",
            "metrics": {
                "silhouette_score": champ_c_bench["silhouette_score"],
                "davies_bouldin_index": champ_c_bench["davies_bouldin_index"],
                "calinski_harabasz_index": champ_c_bench["calinski_harabasz_index"],
                "pca_variance_pct": pca_var_pct,
                "n_clusters": champ_c_bench["k"],
            },
            "benchmarks": clustering_benchmarks,
        },
        "anomaly": {
            "algorithm": champ_a_name,
            "metrics": {
                "anomaly_rate_pct": champ_a_bench["anomaly_rate_pct"],
                "recent_12m_anomaly_rate_pct": champ_a_bench["recent_12m_anomaly_rate_pct"],
                "separation_ratio": champ_a_bench["separation_ratio"],
                "covid_apr2020_recall_pct": champ_a_bench["covid_apr2020_recall_pct"],
                "anomalies_count": champ_a_bench["anomalies_count"],
            },
            "benchmarks": anomaly_benchmarks,
        },
        "last_period": str(df["FECHA"].max().date()),
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if verbose:
        print(f"QUALITY GATE PASSED: Unsupervised artifacts promoted to {model_dir}")
        print("=" * 76)

    return metadata


def main() -> int:
    try:
        train_unsupervised_models(model_dir=ARTIFACTS_DIR, from_raw=True, verbose=True)
        return 0
    except QualityGateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
