"""API contract tests (run with: pytest -q)."""
import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_tolls_catalog(client):
    tolls = client.get("/tolls").json()
    assert len(tolls) == 73
    assert {"code", "name", "department", "operator"} <= tolls[0].keys()


def test_predict_next_month(client):
    r = client.post("/predict", json={"toll": "Camaná", "year": 2026, "month": 4})
    assert r.status_code == 200
    body = r.json()
    assert body["type"] == "forecast" and body["horizon_months"] == 1
    assert body["predicted_flow"] > 0
    assert body["lower"] <= body["predicted_flow"] <= body["upper"]
    assert set(body["model_input"]) == {"CODIGO_PEAJE", "DEPARTAMENTO", "ADMINIST", "MES", "TRIMESTRE",
                                         "TEMPORADA_ALTA", "LAG_1", "LAG_2", "LAG_3", "LAG_12", "MEDIA_3M"}


def test_predict_multi_step(client):
    body = client.post("/predict", json={"toll": "Ica", "year": 2026, "month": 12}).json()
    assert body["horizon_months"] == 9 and len(body["forecast_path"]) == 9


def test_predict_backtest(client):
    body = client.post("/predict", json={"toll": "Camaná", "year": 2025, "month": 6}).json()
    assert body["type"] == "backtest" and body["actual_flow"] > 0


@pytest.mark.parametrize("payload,code", [
    ({"toll": "Nowhere", "year": 2026, "month": 5}, 422),
    ({"toll": "Ica", "year": 2026, "month": 13}, 422),
    ({"toll": "Ica", "year": 2030, "month": 1}, 422),
])
def test_predict_invalid(client, payload, code):
    assert client.post("/predict", json=payload).status_code == code


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["metrics"]["R2"] > 0.9
    assert info["version"].startswith(info["model_name"])


def test_monitoring(client):
    m = client.get("/monitoring").json()
    assert m["overall_status"] in {"healthy", "attention"}
    assert len(m["drift"]) == 6 and len(m["performance"]["monthly"]) == 12
