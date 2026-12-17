"""Unsupervised FastAPI endpoint & validation contract tests (tests/test_api.py)."""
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


def test_tolls_and_clusters_catalog(client):
    tolls = client.get("/tolls").json()
    assert len(tolls) == 73
    assert {"code", "name", "cluster_id", "cluster_name", "pc1", "pc2", "heavy_ratio_pct"} <= tolls[0].keys()

    cl = client.get("/clusters").json()
    assert cl["k"] >= 3
    assert cl["pca_explained_variance_pct"] > 50.0
    assert len(cl["points"]) == 73


def test_analyze_normal_month(client):
    r = client.post("/analyze", json={"toll": "Camaná", "year": 2026, "month": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "historical"
    assert 0.0 <= body["anomaly_score"] <= 100.0
    assert len(body["peer_tolls"]) == 5
    assert set(body["profile_input"]) == {
        "LOG_FLOW", "HEAVY_RATIO", "EXTRA_HEAVY_RATIO", "SEASONALITY_IDX", "VOLATILITY_IQR"
    }
    assert set(body["anomaly_input"]) == {"MOM_PCT", "YOY_PCT", "DEV_FROM_TREND", "HEAVY_SHIFT"}


def test_analyze_historical_covid_anomaly_and_shock(client):
    # Real COVID lockdown April 2020 must be detected automatically as an anomaly without labels
    covid = client.post("/analyze", json={"toll": "Camaná", "year": 2020, "month": 4}).json()
    assert covid["is_anomaly"] is True and covid["anomaly_score"] >= 65.0

    # What-If blockade flow shock must trigger anomaly flag immediately
    shock = client.post("/analyze", json={"toll": "Camaná", "year": 2026, "month": 3, "custom_flow": 5000}).json()
    assert shock["mode"] == "simulation"
    assert shock["is_anomaly"] is True and shock["anomaly_score"] >= 65.0


def test_predict_backward_compat_alias(client):
    r = client.post("/predict", json={"toll": "Ica", "year": 2026, "month": 3})
    assert r.status_code == 200
    assert "anomaly_score" in r.json()


@pytest.mark.parametrize("payload,code", [
    ({"toll": "Nowhere", "year": 2026, "month": 3}, 422),
    ({"toll": "Ica", "year": 2026, "month": 13}, 422),
    ({"toll": "Ica", "year": 2014, "month": 1}, 422),
])
def test_analyze_invalid(client, payload, code):
    assert client.post("/analyze", json=payload).status_code == code


def test_model_info_and_monitoring(client):
    info = client.get("/model-info").json()
    assert info["metrics"]["silhouette_score"] >= 0.30
    assert info["metrics"]["davies_bouldin_index"] <= 1.25
    assert len(info["features"]) == 9

    mon = client.get("/monitoring").json()
    assert mon["overall_status"] in {"healthy", "attention"}
    assert len(mon["drift"]) == 6 and len(mon["performance"]["monthly"]) == 12


def test_validate_csv_endpoint(client):
    valid_csv = (
        "CODIGO_PEAJE,NOMBRE_PEAJE,DEPARTAMENTO,ADMINIST,ANIO,MES,VEH_TOTAL\n"
        "04PE1SCAM1,Camaná,Arequipa,Concesionado,2026,4,76850\n"
    )
    ok = client.post("/data/validate-csv", json={"csv_content": valid_csv})
    assert ok.status_code == 200 and ok.json()["valid"] is True

    bad_neg_csv = (
        "CODIGO_PEAJE,NOMBRE_PEAJE,DEPARTAMENTO,ADMINIST,ANIO,MES,VEH_TOTAL\n"
        "04PE1SCAM1,Camaná,Arequipa,Concesionado,2026,4,-100\n"
    )
    assert client.post("/data/validate-csv", json={"csv_content": bad_neg_csv}).status_code == 422

    bad_schema_csv = "CODIGO_PEAJE,VEH_TOTAL\n04PE1SCAM1,5000\n"
    assert client.post("/data/validate-csv", json={"csv_content": bad_schema_csv}).status_code == 422
