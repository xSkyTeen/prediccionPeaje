# 🛣️ Toll Flow Peru — Unsupervised Toll Clustering & Anomaly Detection MLOps Platform

**Production Unsupervised Machine Learning Application (Unit 2) with Automated CI/CD & Continuous Training (MLOps) Pipelines**  
*Dataset: Ministry of Transport and Communications of Peru (MTC / Provías Nacional) — Monthly Vehicle Flow across 73 Active Toll Stations (2014–2026 I)*  
*Live Production URL:* `https://prediccionpeaje.onrender.com/`  
*(Previous Unit 1 Supervised implementation is preserved at git tag `v1.0-unidad1-supervisado`.)*

---

## 📋 Technical Overview

Without requiring any manual ground-truth labels, **Toll Flow Peru** operationalizes two complementary unsupervised models inside a production DevOps/MLOps lifecycle:

1. **Operational Toll Segmentation (`StandardScaler` -> `PCA 2D` -> `KMeans`, $k=4$):**
   - Models **5 structural station profile features** (`LOG_FLOW`, `HEAVY_RATIO`, `EXTRA_HEAVY_RATIO`, `SEASONALITY_IDX`, `VOLATILITY_IQR`).
   - Explains **65.18%** variance in 2D PCA space (`PC1 = 42.46%`, `PC2 = 22.71%`), achieving **Silhouette Score = 0.3836**, **Davies-Bouldin = 0.7906**, and **Calinski-Harabasz = 63.2**.
   - Discovers 4 operational archetypes across all 73 Peruvian toll stations (*Heavy Freight Trunk Hubs*, *Coastal Seasonal & Port Corridors*, *Inter-Regional Mixed Corridors*, *Regional Light-Traffic Feeders*).
2. **Causal Multivariate Anomaly Detection (`StandardScaler` -> `IsolationForest`):**
   - Models **4 strictly causal temporal deviation features** (`MOM_PCT`, `YOY_PCT`, `DEV_FROM_TREND`, `HEAVY_SHIFT`) across **9,706** toll-month pairs (zero future leakage or cross-toll contamination).
   - Achieves **2.93x Anomaly Separation Ratio**, **83.3% unlabeled recall** on the real April 2020 COVID-19 lockdown shock (vs. 3.7% for LOF & EllipticEnvelope), and **1.53% anomaly rate** over the most recent 12-month window (`2025-04` – `2026-03`).

---

## 🔌 REST API Endpoints (`api/main.py`)

- `GET /health`: Liveness/readiness healthcheck (`{"status": "ok", "model_loaded": true, "model_version": ...}`).
- `GET /tolls`: Catalog of 73 active toll stations with cluster labels, PCA coordinates, and heavy mix.
- `GET /clusters`: 2D PCA projection coordinates, variance breakdown, centroids, and cluster archetype stats.
- `POST /analyze` *(and backward-compatible `POST /predict`)*: Evaluates a station & month (real observation or What-If shock simulation via `custom_flow` / `custom_heavy_pct`), returning `anomaly_score` (`0–100`), `is_anomaly`, `primary_driver`, cluster distance, and Top 5 nearest operational peers.
- `GET /history/{toll}`: Historical time series with causal rolling median and Isolation Forest anomaly flags.
- `GET /model-info`: Full clustering & anomaly benchmarks, PCA variance, hyperparameters, and 9 feature definitions.
- `GET /monitoring`: 6-feature PSI data drift + rolling 12-month national anomaly rate + live inference audit log.
- `GET /data/status`, `GET /data/template-csv`, `POST /data/validate-csv`, `POST /data/upload-csv`, `POST /data/append-records`, `POST /model/retrain`, `POST /data/reset`: Direct browser-based CSV upload, strict schema/range validation, simulated blockade shock injection, live unsupervised retraining with Quality Gate enforcement (`Silhouette >= 0.30`, `Davies-Bouldin <= 1.25`), and in-memory hot-reload.

---

## ⚙️ Automated CI/CD, MLOps Pipelines & Testing

- **Automated Tests (`pytest -v`):**
  - `tests/test_data.py`: Schema, zero-null checks, integer/range bounds, uniqueness, 73 active tolls.
  - `tests/test_features.py`: Exact profile bounds & causal deviation math + zero future/cross-toll leakage.
  - `tests/test_api.py`: Contract verification for `/health`, `/tolls`, `/clusters`, `/analyze`, `/model-info`, `/monitoring`, and `/data/validate-csv`.
  - `tests/test_mlops_pipeline.py`: End-to-end CSV ingestion, blockade shock detection after live retraining, PSI drift CLI exit code `2`, and dataset reset in isolated `tmp_path` sandboxes.
- **GitHub Actions Workflows:**
  - `.github/workflows/ci_cd.yml`: `pytest` -> Docker multi-stage build & live container smoke test (`/health`, `/clusters`, `/analyze`) -> Render deployment hook.
  - `.github/workflows/mlops_retrain.yml`: Monthly cron / `data/raw/**` trigger -> `check_drift.py` -> `train_and_evaluate.py` (with Unsupervised Quality Gate) -> `pytest` -> Git artifact promotion.

---

## 🚀 Local & Docker Commands

```bash
# 1. Train & validate the unsupervised bundle
.venv/bin/python scripts/train_and_evaluate.py

# 2. Check PSI drift & anomaly stability
.venv/bin/python scripts/check_drift.py

# 3. Build React frontend & run FastAPI locally
cd frontend && npm run build && cd ..
.venv/bin/uvicorn api.main:app --reload --port 8000

# 4. Run full automated QA suite
.venv/bin/pytest -v

# 5. Build & verify production Docker image
docker build -t toll-flow-peru:latest .
docker run --rm -p 8000:8000 toll-flow-peru:latest
```
