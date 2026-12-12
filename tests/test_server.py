from pathlib import Path
import sys

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from server.app import app, create_app

SAMPLE_PAYLOAD = {
    "CreditScore": 619,
    "Gender": "Female",
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88,
}


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_endpoint_with_string_gender():
    with TestClient(app) as client:
        response = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["churn"] is bool(body["prediction"])
    assert 0.0 <= body["probability"] <= 1.0


def test_predict_endpoint_with_numeric_gender():
    payload = {**SAMPLE_PAYLOAD, "Gender": 1}
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)


def test_predict_endpoint_invalid_gender():
    payload = {**SAMPLE_PAYLOAD, "Gender": "Other"}
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_endpoint_missing_model(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    isolated_app = create_app()
    with TestClient(isolated_app) as client:
        response = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert response.status_code == 503


def test_mlflow_model_loading(monkeypatch, tmp_path: Path):
    import joblib
    import mlflow
    import mlflow.sklearn

    local_model = joblib.load(PROJECT_ROOT / "models" / "classifier.joblib")
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("server-test")
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(
            local_model,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            registered_model_name="srv-model",
        )
        model_uri = f"runs:/{run.info.run_id}/model"

    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MLFLOW_MODEL_URI", model_uri)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nonexistent.joblib"))

    mlflow_app = create_app()
    with TestClient(mlflow_app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["model_source"] == f"mlflow:{model_uri}"

        pred_resp = client.post("/predict", json=SAMPLE_PAYLOAD)
        assert pred_resp.status_code == 200
        assert pred_resp.json()["prediction"] in (0, 1)
