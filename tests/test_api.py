import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "test.db"))
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info_lists_options(client):
    info = client.get("/api/model").json()
    assert "Contract" in info["feature_options"]["categorical"]
    assert 0 < info["threshold"] < 1


def test_metrics(client):
    m = client.get("/api/metrics").json()
    assert {"comparison", "selected_model", "test_metrics"} <= m.keys()


def test_predict(client, sample_customer):
    r = client.post("/api/predict", json=sample_customer)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}


def test_predict_is_saved_to_history(client, sample_customer):
    client.post("/api/predict", json=sample_customer)
    history = client.get("/api/predictions").json()
    assert len(history) == 1
    assert history[0]["customer"]["Contract"] == "Month-to-month"


@pytest.mark.parametrize(
    "field,value",
    [("InternetService", "Fibre"), ("tenure", -1), ("MonthlyCharges", "cheap"), ("Contract", None)],
)
def test_invalid_input_is_rejected(client, sample_customer, field, value):
    r = client.post("/api/predict", json={**sample_customer, field: value})
    assert r.status_code == 422


def test_missing_field_is_rejected(client, sample_customer):
    del sample_customer["tenure"]
    assert client.post("/api/predict", json=sample_customer).status_code == 422


def test_batch(client, sample_customer):
    r = client.post("/api/predict/batch", json={"customers": [sample_customer, sample_customer]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 2
