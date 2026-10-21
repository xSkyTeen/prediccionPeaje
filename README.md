# 🛣️ Toll Flow Peru — Intelligent Vehicle-Flow Forecasting & MLOps Platform

**Production Supervised Machine Learning Application with Automated CI/CD & Continuous Training (MLOps) Pipelines**  
*Dataset: Ministry of Transport and Communications of Peru (MTC / Provías Nacional) — Monthly Vehicle Flow at 73 Active Toll Plants (2014–2026 I)*

---

## 📋 Table of Contents (Technical Report for IT & MLOps Teams)
1. [Tools, Platforms & Technologies (2 pts)](#1-tools-platforms--technologies)
2. [Source Code Organization (2 pts)](#2-source-code-organization)
3. [Initial Deployment Considerations & Cloud Guide (2 pts)](#3-initial-deployment-considerations--cloud-guide)
4. [Continuous Integration & MLOps Maintenance Workflows (2 pts)](#4-continuous-integration--mlops-maintenance-workflows)
5. [Live Verification & Testing Guide (Presentation Demo)](#5-live-verification--testing-guide-presentation-demo)

---

## 1. Tools, Platforms & Technologies

| Layer | Technology | Version | Purpose in Production & MLOps |
| :--- | :--- | :--- | :--- |
| **ML & Feature Engineering** | `scikit-learn`, `pandas`, `numpy`, `joblib` | `>=1.5` | `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) + `HistGradientBoostingRegressor` pipeline with `TimeSeriesSplit(3)` cross-validation |
| **Backend Inference API** | `FastAPI`, `Uvicorn`, `Pydantic v2` | `>=0.115` | High-performance REST endpoints (`/health`, `/predict`, `/model-info`, `/tolls`, `/history/{toll}`, `/monitoring`) + static SPA hosting |
| **Interactive Web UI** | `React 19`, `Vite 7`, `Framer Motion 12`, `Recharts 3` | `19.x` | Bilingual (`EN` / `ES`) Apple HIG interface with spring physics, live toll plaza telemetry simulation, and PSI drift simulator |
| **Quality Assurance** | `pytest`, `httpx` | `>=8.3` | 21 automated tests across data schema (`test_data.py`), anti-leakage lag math (`test_features.py`), and API contracts (`test_api.py`) |
| **Containerization** | `Docker` (Multi-stage `node:22-alpine` + `python:3.12-slim`) | `24+` | Single immutable container image serving both FastAPI and the compiled React bundle with built-in `/health` `HEALTHCHECK` |
| **CI/CD & MLOps (CT)** | `GitHub Actions` (`ci_cd.yml`, `mlops_retrain.yml`) | `v4/v5` | Automated testing, Docker smoke verification, PSI drift monitoring, model retraining with Quality Gate, and zero-downtime deployment |
| **Cloud Hosting (PaaS)** | `Render.com` / `Hugging Face Spaces` / `Railway` | Docker | Managed container hosting with automatic deployment on `git push` and continuous health probing on `GET /health` |

---

## 2. Source Code Organization

```text
PREDICCIONpEAJES/
├── api/
│   ├── __init__.py
│   ├── main.py                  # FastAPI service (/health, /predict, /model-info, /tolls, /monitoring + SPA mount)
│   ├── predictor.py             # TollPredictor: 11 leakage-free features, recursive forecasting & PSI drift
│   └── schemas.py               # Strict Pydantic v2 request/response contracts
├── app/
│   └── streamlit_app.py         # Companion English Streamlit interface
├── artifacts/                   # Versioned Model Registry (tracked in Git for atomic deployments)
│   ├── model.joblib             # Trained scikit-learn Pipeline (OneHot + StandardScaler + HistGradientBoosting)
│   ├── metadata.json            # Model version, hyperparameters, test metrics (R²=0.9859, MAPE=8.02%)
│   └── history.csv              # Clean consolidated historical series (11,495 toll-month records)
├── data/
│   └── raw/
│       └── peajes_2014_2026.csv # Raw MTC / Provías Nacional dataset for automated retraining
├── frontend/                    # React 19 + Vite + Framer Motion + Recharts Web Application
│   ├── src/
│   │   ├── components/
│   │   │   ├── SpringControl.jsx     # Apple HIG SpringButton & SegmentedControl
│   │   │   ├── TrafficAnimations.jsx # Live 2-lane toll plaza traffic simulator & 11-feature pipeline
│   │   │   ├── ModelInfoTab.jsx      # Model metrics, benchmark chart, Actual vs Predicted scatter
│   │   │   └── MonitoringTab.jsx     # PSI drift bars, What-If drift simulator & audit log
│   │   ├── App.jsx
│   │   ├── i18n.js              # Instant English (EN) / Spanish (ES) localization dictionary
│   │   └── styles.css           # Pastel Turquoise Apple HIG Liquid Glass theme
│   └── package.json
├── notebooks/
│   └── Toll_Flow_Peru_Colab.ipynb    # Exploratory Data Analysis & model training notebook
├── scripts/
│   ├── check_drift.py           # CLI & CI Population Stability Index (PSI) drift detector
│   └── train_and_evaluate.py    # Automated retraining pipeline with MLOps Quality Gate (R² >= 0.95)
├── tests/
│   ├── test_data.py             # Data types, ranges, non-nulls, and 73 active tolls validation
│   ├── test_features.py         # Exact lag math & strict anti-data-leakage verification
│   └── test_api.py              # HTTP 200/422 contract tests for /health, /predict, /model-info, /monitoring
├── .github/workflows/
│   ├── ci_cd.yml                # Continuous Integration & Continuous Deployment pipeline
│   └── mlops_retrain.yml        # Continuous Training (CT) & Drift Monitoring MLOps pipeline
├── Dockerfile                   # Single multi-stage production container definition
├── render.yaml                  # Infrastructure-as-Code blueprint for Render.com deployment
├── requirements.txt             # Minimal Python production dependencies
└── main.py                      # Direct local launcher (`python main.py`)
```

---

## 3. Initial Deployment Considerations & Cloud Guide

### 3.1 Environment Variables & Hardware Requirements
- **`PORT`**: Port bound by Uvicorn (defaults to `8000`; automatically injected by Render, Railway, or Cloud Run).
- **`MODEL_DIR`**: Path to the model artifacts directory (defaults to `/app/artifacts`).
- **Resource Footprint**:
  - RAM: `~210 MB` at runtime (`HistGradientBoostingRegressor` + `11,495` historical rows in memory).
  - CPU: `0.5 vCPU` sufficient (`p50` inference latency is `< 3 ms`).
  - Health Check Endpoint: `GET /health` returns HTTP `200 OK` with `{"status": "ok", "model_loaded": true}`.

### 3.2 Where and How to Deploy to Production (3 Free Cloud Options)

#### Option A: Render.com (Recommended — 1-Click via `render.yaml`)
1. Push this project to a GitHub repository:
   ```bash
   git init
   git add .
   git commit -m "feat: Toll Flow Peru FastAPI + React + MLOps pipelines"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USER>/<YOUR_REPO>.git
   git push -u origin main
   ```
2. Sign in to **[render.com](https://render.com)** with GitHub → Click **New +** → **Web Service** (or **Blueprint**).
3. Select your repository. Render automatically detects the `Dockerfile` and `render.yaml`:
   - **Runtime**: `Docker`
   - **Health Check Path**: `/health`
   - **Plan**: `Free`
4. Click **Create Web Service**. In ~2 minutes your app is live at `https://toll-flow-peru-mlops.onrender.com` serving both the React UI (`/`) and Swagger API (`/docs`).

#### Option B: Hugging Face Spaces (Docker SDK — Free 16 GB RAM & Fast CPU)
1. Go to **[huggingface.co/spaces](https://huggingface.co/spaces)** → **Create new Space**.
2. Choose **Docker** as the Space SDK (select *Blank*) and set visibility to **Public**.
3. Push this repository to your Hugging Face Space remote (setting `PORT=7860` in Space Variables, or adding `app_port: 8000` in the Space README header).

#### Option C: Local Docker Container Verification
```bash
docker build -t toll-flow-peru:latest .
docker run --rm -p 8000:8000 toll-flow-peru:latest
```

---

## 4. Continuous Integration & MLOps Maintenance Workflows

### 4.1 Pipeline 1: Software CI/CD (`.github/workflows/ci_cd.yml`)
Triggered on every `git push` or `pull_request` to `main`:
1. **Unit & Contract Testing (`pytest -v`)**:
   - `tests/test_data.py`: Validates schema, data types, non-negative vehicle flows, zero nulls, zero `(CODIGO_PEAJE, ANIO, MES)` duplicates, and 73 active toll stations.
   - `tests/test_features.py`: Verifies exact calculation of `LAG_1`, `LAG_2`, `LAG_3`, `LAG_12`, `MEDIA_3M` and proves mathematically that mutating future flows does not alter current features (zero data leakage).
   - `tests/test_api.py`: Verifies `200 OK` on `/health`, `/predict`, `/model-info`, `/tolls`, `/monitoring` and `422 Unprocessable Entity` on invalid requests.
2. **Docker Build & Live Smoke Test**: Builds the production container, boots Uvicorn, and verifies `GET /health` and `POST /predict` over HTTP.
3. **Continuous Deployment**: Triggers the production deployment webhook (`RENDER_DEPLOY_HOOK_URL`) or platform Git auto-deploy.

### 4.2 Pipeline 2: MLOps Drift Monitoring & Automated Retraining (`.github/workflows/mlops_retrain.yml`)
Triggered automatically on a monthly cron schedule (`0 6 1 * *`), whenever `data/raw/peajes_2014_2026.csv` is updated, or manually via `workflow_dispatch`:
1. **Data Drift Detection (`scripts/check_drift.py`)**:
   - Computes the **Population Stability Index ($\text{PSI}$)** across `VEH_TOTAL`, `LAG_1`, `LAG_2`, `LAG_3`, `LAG_12`, and `MEDIA_3M` comparing the 24-month post-COVID reference window against the latest 12-month production window:
     $$\text{PSI} = \sum_{i=1}^{10} (C_i - R_i) \ln\left(\frac{C_i}{R_i}\right)$$
   - Decision thresholds: $\text{PSI} < 0.10$ (**Stable**), $0.10 \le \text{PSI} < 0.25$ (**Moderate Watch**), $\text{PSI} \ge 0.25$ (**Critical Drift — Retrain Triggered**).
2. **Automated Retraining & Quality Gate (`scripts/train_and_evaluate.py`)**:
   - Re-runs data consolidation, feature engineering, and `RandomizedSearchCV` over `TimeSeriesSplit(n_splits=3)` across `Ridge`, `RandomForestRegressor`, and `HistGradientBoostingRegressor`.
   - **Quality Gate**: The new champion model overwrites `artifacts/model.joblib` and `artifacts/metadata.json` **only if** $R^2 \ge 0.95$ AND $\text{RMSE}_{\text{model}} < \text{RMSE}_{\text{baseline (LAG\_12)}}$.
3. **Post-Training Validation & Registry Commit**:
   - Runs `pytest -v` against the new artifact and commits the updated `artifacts/` back to the repository, triggering zero-downtime redeployment.

---

## 5. Live Verification & Testing Guide (Presentation Demo)

Run these commands during the live technical presentation to demonstrate both pipelines working end-to-end:

```bash
# 1. Run all 21 automated tests (Data + Features + API)
.venv/bin/python -m pytest -v

# 2. Check current production Data Drift (PSI < 0.10 -> Healthy)
.venv/bin/python scripts/check_drift.py

# 3. Simulate a +30% traffic regime shock to demonstrate MLOps Drift Detection
.venv/bin/python scripts/check_drift.py --simulate-shift 30

# 4. Run the Automated Retraining & Quality Gate Pipeline
.venv/bin/python scripts/train_and_evaluate.py
```
