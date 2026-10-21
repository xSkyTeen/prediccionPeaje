"""Toll Flow Peru — FastAPI service.

Endpoints
---------
GET  /health        liveness / readiness for production health checks
POST /predict       toll + year + month  ->  predicted monthly vehicle flow
GET  /model-info    model version, training date, metrics, hyper-parameters
GET  /tolls         catalog of active toll plants (selector in the UI)
GET  /history/{toll}  historical monthly flow + seasonality for one toll
GET  /monitoring    data drift (PSI), recent performance and service stats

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

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .predictor import PredictionError, TollPredictor
from .schemas import HealthResponse, PredictRequest, PredictResponse

log = logging.getLogger("toll-flow-api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")

STARTED = time.time()
STATE: dict = {"predictor": None, "requests": 0, "predictions": 0, "errors": 0, "latencies": deque(maxlen=500),
               "recent": deque(maxlen=15)}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        STATE["predictor"] = TollPredictor()
        log.info("Model loaded: %s", STATE["predictor"].version)
    except Exception:  # keep the service up so /health can report the failure
        log.exception("Could not load model artifacts")
    yield


app = FastAPI(title="Toll Flow Peru API", version="1.0.0", lifespan=lifespan,
              description="Monthly vehicle-flow forecasting for Peruvian toll plants (MTC open data).")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
                   allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    STATE["requests"] += 1
    STATE["latencies"].append((time.perf_counter() - t0) * 1000)
    if response.status_code >= 500:
        STATE["errors"] += 1
    return response


def predictor() -> TollPredictor:
    if STATE["predictor"] is None:
        raise HTTPException(503, "Model not loaded")
    return STATE["predictor"]


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health():
    p = STATE["predictor"]
    return {"status": "ok" if p else "degraded", "model_loaded": p is not None,
            "model_version": p.version if p else None, "uptime_seconds": round(time.time() - STARTED, 1),
            "timestamp": datetime.now(timezone.utc).isoformat()}


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    try:
        out = predictor().predict(req.toll, req.year, req.month)
    except PredictionError as e:
        raise HTTPException(422, str(e))
    STATE["predictions"] += 1
    STATE["recent"].appendleft({
        "at": datetime.now(timezone.utc).isoformat(), "toll": out["toll_name"], "period": out["period"],
        "predicted_flow": out["predicted_flow"], "type": out["type"],
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
    return out


@app.get("/model-info", tags=["model"])
def model_info():
    return predictor().model_info()


@app.get("/tolls", tags=["model"])
def tolls():
    return predictor().tolls()


@app.get("/history/{toll}", tags=["model"])
def history(toll: str, months: int | None = None):
    try:
        return predictor().toll_history(toll, months)
    except PredictionError as e:
        raise HTTPException(404, str(e))


@app.get("/monitoring", tags=["ops"])
def monitoring():
    lat = sorted(STATE["latencies"])
    service = {
        "uptime_seconds": round(time.time() - STARTED, 1), "requests": STATE["requests"],
        "predictions": STATE["predictions"], "server_errors": STATE["errors"],
        "latency_p50_ms": round(lat[len(lat) // 2], 2) if lat else 0,
        "latency_p95_ms": round(lat[int(len(lat) * 0.95) - 1], 2) if lat else 0,
        "recent_predictions": list(STATE["recent"]),
    }
    return {**predictor().monitoring(), "service": service, "model_version": predictor().version}


# --- Serve the built React UI (single-container deployment) -------------------
DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else DIST / "index.html")
