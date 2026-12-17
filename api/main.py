"""Toll Flow Peru — Unsupervised MLOps FastAPI Service.

Endpoints
---------
GET  /health               liveness / readiness for production health checks
GET  /tolls                catalog of 73 active toll plants with cluster assignments
GET  /clusters             PCA 2D projections, cluster centroids, and archetype summaries
POST /analyze              unsupervised cluster profile + Isolation Forest anomaly score
POST /predict              backward-compatible alias delegating to /analyze
GET  /history/{toll}       historical monthly flow + anomaly timeline for one toll
GET  /model-info           unsupervised metrics (Silhouette, Davies-Bouldin, SepRatio), benchmarks & schemas
GET  /monitoring           data drift (PSI) + 12M anomaly rate stability + live audit log
GET  /data/status          current dataset rows, periods, and last-12-months evaluation window
GET  /data/template-csv    downloadable CSV template for the next month
POST /data/validate-csv    dry-run validation of CSV content (schema, nulls, ranges)
POST /data/upload-csv      validate + append CSV + live unsupervised retraining + hot-reload
POST /data/append-records  validate + append JSON records or simulated month + live retrain
POST /model/retrain        retrain unsupervised pipeline on current dataset & hot-reload
POST /data/reset           reset dataset back to baseline cutoff (e.g. 2026-03) & retrain

Run:  uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .data_manager import (
    DataValidationError,
    append_and_consolidate_dataset,
    generate_csv_template,
    generate_next_month_batch,
    get_split_summary,
    parse_csv_bytes,
    reset_dataset_to_period,
    retrain_and_promote,
    validate_and_normalize_df,
)
from .schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    AppendRecordsRequest,
    CsvPayloadRequest,
    HealthResponse,
    ResetDatasetRequest,
)
from .unsupervised import AnalysisError, UnsupervisedTollEngine

log = logging.getLogger("toll-flow-unsupervised-api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")

STARTED = time.time()
STATE: dict = {
    "engine": None,
    "requests": 0,
    "analyses": 0,
    "anomalies_flagged": 0,
    "errors": 0,
    "latencies": deque(maxlen=500),
    "recent": deque(maxlen=15),
    "ingestion_log": deque(maxlen=15),
}


def reload_engine() -> UnsupervisedTollEngine:
    """Hot-reload UnsupervisedTollEngine in memory after dataset update or retraining."""
    STATE["engine"] = UnsupervisedTollEngine()
    log.info("Hot-reloaded unsupervised bundle: %s (last_period=%s)", STATE["engine"].version, STATE["engine"].last_period)
    return STATE["engine"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        reload_engine()
    except Exception:
        log.exception("Could not load unsupervised model artifacts")
    yield


app = FastAPI(
    title="Toll Flow Peru — Unsupervised MLOps API",
    version="2.0.0",
    lifespan=lifespan,
    description=(
        "Unsupervised Operational Toll Clustering (PCA + K-Means) and Multivariate Anomaly Detection "
        "(Isolation Forest) for Peruvian toll stations with automated CI/CD & MLOps pipelines."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    STATE["requests"] += 1
    STATE["latencies"].append((time.perf_counter() - t0) * 1000)
    if response.status_code >= 500:
        STATE["errors"] += 1
    return response


def engine() -> UnsupervisedTollEngine:
    if STATE["engine"] is None:
        raise HTTPException(503, "Unsupervised model bundle not loaded")
    return STATE["engine"]


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health():
    eng = STATE["engine"]
    return {
        "status": "ok" if eng else "degraded",
        "model_loaded": eng is not None,
        "model_version": eng.version if eng else None,
        "uptime_seconds": round(time.time() - STARTED, 1),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _run_analysis(req: AnalyzeRequest) -> dict:
    t0 = time.perf_counter()
    try:
        out = engine().analyze(
            req.toll,
            req.year,
            req.month,
            custom_flow=req.custom_flow,
            custom_heavy_pct=req.custom_heavy_pct,
        )
    except AnalysisError as e:
        raise HTTPException(422, str(e))

    STATE["analyses"] += 1
    if out["is_anomaly"]:
        STATE["anomalies_flagged"] += 1

    STATE["recent"].appendleft({
        "at": datetime.now(timezone.utc).isoformat(),
        "toll": out["toll_name"],
        "period": out["period"],
        "cluster_name": out["cluster"]["cluster_name"],
        "evaluated_flow": out["evaluated_flow"],
        "anomaly_score": out["anomaly_score"],
        "is_anomaly": out["is_anomaly"],
        "mode": out["mode"],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    })
    return out


@app.post("/analyze", response_model=AnalyzeResponse, tags=["unsupervised"])
def analyze(req: AnalyzeRequest):
    return _run_analysis(req)


@app.post("/predict", response_model=AnalyzeResponse, tags=["unsupervised"])
def predict_compat(req: AnalyzeRequest):
    """Backward-compatible endpoint delegating to POST /analyze."""
    return _run_analysis(req)


@app.get("/clusters", tags=["unsupervised"])
def clusters():
    return engine().clusters_overview()


@app.get("/model-info", tags=["model"])
def model_info():
    return engine().model_info()


@app.get("/tolls", tags=["model"])
def tolls():
    return engine().tolls()


@app.get("/history/{toll}", tags=["model"])
def history(toll: str, months: int | None = None):
    try:
        return engine().toll_history(toll, months)
    except AnalysisError as e:
        raise HTTPException(404, str(e))


@app.get("/monitoring", tags=["ops"])
def monitoring():
    lat = sorted(STATE["latencies"])
    service = {
        "uptime_seconds": round(time.time() - STARTED, 1),
        "requests": STATE["requests"],
        "analyses": STATE["analyses"],
        "predictions": STATE["analyses"],
        "anomalies_flagged": STATE["anomalies_flagged"],
        "server_errors": STATE["errors"],
        "latency_p50_ms": round(lat[len(lat) // 2], 2) if lat else 0,
        "latency_p95_ms": round(lat[int(len(lat) * 0.95) - 1], 2) if lat else 0,
        "recent_analyses": list(STATE["recent"]),
    }
    return {**engine().monitoring(), "service": service, "model_version": engine().version}


# --- Direct Web Data Ingestion, Validation & Live Retraining Endpoints --------

@app.get("/data/status", tags=["data-mlops"])
def data_status():
    eng = engine()
    split_summary = get_split_summary(eng.history)
    return {
        "model_version": eng.version,
        "trained_at": eng.trained_at,
        "metrics": eng.model_info()["metrics"],
        "split": split_summary,
        "ingestion_log": list(STATE["ingestion_log"]),
    }


@app.get("/data/template-csv", tags=["data-mlops"])
def data_template_csv():
    eng = engine()
    csv_text = generate_csv_template(model_dir=eng.model_dir)
    next_period = (eng.last_period + pd.DateOffset(months=1)).strftime("%Y_%m")
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="peajes_lote_{next_period}.csv"'},
    )


@app.post("/data/validate-csv", tags=["data-mlops"])
def validate_csv(req: CsvPayloadRequest):
    eng = engine()
    try:
        raw_df = parse_csv_bytes(req.csv_content.encode("utf-8"))
        clean_df, report = validate_and_normalize_df(raw_df, model_dir=eng.model_dir)
    except DataValidationError as e:
        raise HTTPException(422, {"message": str(e), "errors": e.errors})
    preview = clean_df.head(8).assign(FECHA=clean_df["FECHA"].dt.strftime("%Y-%m")).to_dict(orient="records")
    return {"valid": True, "validation": report, "preview": preview}


@app.post("/data/upload-csv", tags=["data-mlops"])
def upload_csv(req: CsvPayloadRequest):
    t0 = time.perf_counter()
    eng = engine()
    try:
        raw_df = parse_csv_bytes(req.csv_content.encode("utf-8"))
        clean_df, val_report = validate_and_normalize_df(raw_df, model_dir=eng.model_dir)
        _, append_report = append_and_consolidate_dataset(clean_df, model_dir=eng.model_dir)
        retrain_report = retrain_and_promote(model_dir=eng.model_dir) if req.retrain else None
        new_eng = reload_engine()
    except DataValidationError as e:
        raise HTTPException(422, {"message": str(e), "errors": e.errors})

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    m = new_eng.model_info()["metrics"]
    log_entry = {
        "at": datetime.now(timezone.utc).isoformat(),
        "source": "CSV Upload",
        "rows_validated": val_report["rows_consolidated"],
        "net_new_rows": append_report["net_new_rows"],
        "periods": val_report["periods_in_batch"],
        "new_last_period": append_report["current_last_period"],
        "model_version": new_eng.version,
        "eval_window": f"{append_report['split']['eval_from']} -> {append_report['split']['eval_to']} (12M)",
        "silhouette": round(m.get("silhouette_score", 0.0), 4),
        "anomaly_rate": round(m.get("anomaly_rate_pct", 0.0), 2),
        "elapsed_ms": elapsed_ms,
    }
    STATE["ingestion_log"].appendleft(log_entry)
    return {
        "status": "ok",
        "validation": val_report,
        "dataset_update": append_report,
        "retrain": retrain_report,
        "model_version": new_eng.version,
        "elapsed_ms": elapsed_ms,
    }


@app.post("/data/append-records", tags=["data-mlops"])
def append_records(req: AppendRecordsRequest):
    t0 = time.perf_counter()
    eng = engine()
    try:
        if req.simulate_next_month:
            raw_df = generate_next_month_batch(
                growth_pct=req.growth_pct,
                inject_anomalies=req.inject_anomalies,
                model_dir=eng.model_dir,
            )
            shock_txt = f", {req.inject_anomalies} shocks" if req.inject_anomalies > 0 else ""
            source_label = f"Next-Month Batch (+{req.growth_pct:.1f}%{shock_txt})"
        elif req.records:
            raw_df = pd.DataFrame(req.records)
            source_label = f"Web Form ({len(req.records)} row{'s' if len(req.records) != 1 else ''})"
        else:
            raise DataValidationError("Provide either 'records' or set 'simulate_next_month=True'.")

        clean_df, val_report = validate_and_normalize_df(raw_df, model_dir=eng.model_dir)
        _, append_report = append_and_consolidate_dataset(clean_df, model_dir=eng.model_dir)
        retrain_report = retrain_and_promote(model_dir=eng.model_dir) if req.retrain else None
        new_eng = reload_engine()
    except DataValidationError as e:
        raise HTTPException(422, {"message": str(e), "errors": e.errors})

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    m = new_eng.model_info()["metrics"]
    log_entry = {
        "at": datetime.now(timezone.utc).isoformat(),
        "source": source_label,
        "rows_validated": val_report["rows_consolidated"],
        "net_new_rows": append_report["net_new_rows"],
        "periods": val_report["periods_in_batch"],
        "new_last_period": append_report["current_last_period"],
        "model_version": new_eng.version,
        "eval_window": f"{append_report['split']['eval_from']} -> {append_report['split']['eval_to']} (12M)",
        "silhouette": round(m.get("silhouette_score", 0.0), 4),
        "anomaly_rate": round(m.get("anomaly_rate_pct", 0.0), 2),
        "elapsed_ms": elapsed_ms,
    }
    STATE["ingestion_log"].appendleft(log_entry)
    return {
        "status": "ok",
        "validation": val_report,
        "dataset_update": append_report,
        "retrain": retrain_report,
        "model_version": new_eng.version,
        "elapsed_ms": elapsed_ms,
    }


@app.post("/model/retrain", tags=["data-mlops"])
def retrain_endpoint():
    t0 = time.perf_counter()
    eng = engine()
    try:
        retrain_report = retrain_and_promote(model_dir=eng.model_dir)
        new_eng = reload_engine()
    except DataValidationError as e:
        raise HTTPException(422, {"message": str(e), "errors": e.errors})
    return {
        "status": "ok",
        "retrain": retrain_report,
        "model_version": new_eng.version,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/data/reset", tags=["data-mlops"])
def reset_endpoint(req: ResetDatasetRequest):
    t0 = time.perf_counter()
    eng = engine()
    try:
        res = reset_dataset_to_period(max_period_str=req.max_period, model_dir=eng.model_dir)
        new_eng = reload_engine()
    except DataValidationError as e:
        raise HTTPException(422, {"message": str(e), "errors": e.errors})

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    m = new_eng.model_info()["metrics"]
    STATE["ingestion_log"].appendleft({
        "at": datetime.now(timezone.utc).isoformat(),
        "source": f"Dataset Reset (<= {req.max_period})",
        "rows_validated": res["rows_remaining"],
        "net_new_rows": 0,
        "periods": [req.max_period],
        "new_last_period": req.max_period,
        "model_version": new_eng.version,
        "eval_window": f"{res['retrain']['split']['eval_from']} -> {res['retrain']['split']['eval_to']} (12M)",
        "silhouette": round(m.get("silhouette_score", 0.0), 4),
        "anomaly_rate": round(m.get("anomaly_rate_pct", 0.0), 2),
        "elapsed_ms": elapsed_ms,
    })
    return {"status": "ok", **res, "model_version": new_eng.version, "elapsed_ms": elapsed_ms}


# --- Serve the built React UI (single-container deployment) -------------------
DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else DIST / "index.html")
