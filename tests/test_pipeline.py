from pathlib import Path
import sys

import pytest
from prefect.testing.utilities import prefect_test_harness

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pipeline_prefect
from churn_pipeline.flows import (
    api,
    build_scheduled_deployments,
    cd,
    churn_training_flow,
    mlflow_ui,
    serve_scheduled_flows,
)
from churn_pipeline.tasks import (
    DEFAULT_MLFLOW_TRACKING_URI,
    build_docker_image,
    evaluate_model,
    load_model,
    log_mlflow_run,
    prepare_data,
    push_docker_image,
    resolve_mlflow_tracking_uri,
    run_docker_container,
    save_model,
    start_api,
    start_mlflow_ui,
    train_model,
)


@pytest.fixture(scope="session", autouse=True)
def prefect_harness():
    with prefect_test_harness():
        yield


@pytest.fixture(scope="module")
def prepared_data():
    return prepare_data.fn()


@pytest.fixture(scope="module")
def trained_model(prepared_data):
    x_train, _, y_train, _ = prepared_data
    return train_model.fn(x_train, y_train)


def test_prepare_data(prepared_data):
    x_train, x_test, y_train, y_test = prepared_data
    assert len(x_train) == 8000
    assert len(x_test) == 2000
    assert len(y_train) == 8000
    assert len(y_test) == 2000
    assert list(x_train.columns) == [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]
    assert x_train.select_dtypes(include=["object", "str"]).empty
    assert set(y_train.unique()) == {0, 1}


def test_train_and_evaluate_model(prepared_data, trained_model):
    _, x_test, _, y_test = prepared_data
    accuracy = evaluate_model.fn(trained_model, x_test, y_test)
    assert 0.80 <= accuracy <= 1.0


def test_save_and_load_model(tmp_path: Path, prepared_data, trained_model):
    _, x_test, _, _ = prepared_data
    model_path = tmp_path / "classifier.joblib"
    saved = save_model.fn(trained_model, model_path=model_path)
    assert saved.exists()
    loaded = load_model.fn(model_path=saved)
    assert (loaded.predict(x_test) == trained_model.predict(x_test)).all()


def test_churn_training_flow(tmp_path: Path):
    model_path = tmp_path / "flow_model.joblib"
    tracking_uri = f"sqlite:///{tmp_path / 'flow_mlflow.db'}"
    saved_path, accuracy = churn_training_flow(
        model_path=model_path,
        mlflow_tracking_uri=tracking_uri,
    )
    assert saved_path.exists()
    assert (tmp_path / "flow_mlflow.db").exists()
    assert 0.80 <= accuracy <= 1.0


def test_build_scheduled_deployments():
    cron_deployments = build_scheduled_deployments(cron="0 2 * * *")
    assert len(cron_deployments) == 1
    assert cron_deployments[0].name == "scheduled-churn-training"

    interval_deployments = build_scheduled_deployments(interval_seconds=3600)
    assert len(interval_deployments) == 1
    assert interval_deployments[0].name == "scheduled-churn-training"


def test_serve_scheduled_flows_runs_immediately(monkeypatch):
    events: list[str] = []

    monkeypatch.setattr(
        "churn_pipeline.flows.churn_training_flow",
        lambda mlflow_tracking_uri=None: events.append(f"train:{mlflow_tracking_uri}"),
    )
    monkeypatch.setattr(
        "churn_pipeline.flows.build_scheduled_deployments",
        lambda cron=None, interval_seconds=None, mlflow_tracking_uri=None: ["dep"],
    )
    monkeypatch.setattr(
        "churn_pipeline.flows.serve",
        lambda *deps: events.append(f"serve:{len(deps)}"),
    )

    serve_scheduled_flows(cron="0 2 * * *", mlflow_tracking_uri="http://127.0.0.1:5000")
    assert events == ["train:http://127.0.0.1:5000", "serve:1"]

    events.clear()
    pipeline_prefect.main(["--flow", "serve", "--no-run-immediately"])
    assert events == ["serve:1"]


def test_api_flow_and_cli(monkeypatch):
    calls: list[tuple[object, str, int]] = []

    def fake_run(application, host: str, port: int) -> None:
        calls.append((application, host, port))

    monkeypatch.setattr("churn_pipeline.tasks.uvicorn.run", fake_run)

    start_api.fn(host="0.0.0.0", port=8000)
    api(host="127.0.0.1", port=8080)
    pipeline_prefect.main(["--flow", "api", "--host", "0.0.0.0", "--port", "9000"])

    assert [(host, port) for _, host, port in calls] == [
        ("0.0.0.0", 8000),
        ("127.0.0.1", 8080),
        ("0.0.0.0", 9000),
    ]


def test_cd_flow_and_docker_tasks(monkeypatch):
    commands: list[list[str]] = []

    def fake_subprocess_run(cmd, check=True, text=True, capture_output=True):
        commands.append(cmd)

        class Result:
            stdout = "container-123\n"

        return Result()

    monkeypatch.setattr("churn_pipeline.tasks.subprocess.run", fake_subprocess_run)

    built = build_docker_image.fn(image_name="custom-app", tag="v1")
    assert built == "custom-app:v1"

    pushed = push_docker_image.fn(image_name="custom-app", tag="v1", docker_user="alice")
    assert pushed == "alice/custom-app:v1"

    cid = run_docker_container.fn(
        image_ref="alice/custom-app:v1",
        container_name="test-c",
        host_port=8080,
        container_port=8000,
    )
    assert cid == "container-123"

    commands.clear()
    image_ref, container_id = cd(image_name="fastapi-mlflow-app", host_port=8001)
    assert image_ref == "fastapi-mlflow-app:latest"
    assert container_id == "container-123"
    assert [cmd[:2] for cmd in commands] == [
        ["docker", "build"],
        ["docker", "rm"],
        ["docker", "run"],
    ]

    commands.clear()
    pipeline_prefect.main(
        [
            "--flow",
            "cd",
            "--image-name",
            "john_doe_4ds_mlops",
            "--docker-user",
            "jdoe",
            "--host-port",
            "9000",
        ]
    )
    assert [cmd[:2] for cmd in commands] == [
        ["docker", "build"],
        ["docker", "tag"],
        ["docker", "push"],
        ["docker", "rm"],
        ["docker", "run"],
    ]
    assert commands[2] == ["docker", "push", "jdoe/john_doe_4ds_mlops:latest"]
    assert "9000:8000" in commands[4]


def test_log_mlflow_run(monkeypatch, tmp_path: Path, prepared_data, trained_model):
    import mlflow
    from mlflow.tracking import MlflowClient

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    previous_uri = mlflow.get_tracking_uri()
    try:
        _, x_test, _, y_test = prepared_data
        model_path = tmp_path / "classifier.joblib"
        save_model.fn(trained_model, model_path=model_path)

        tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
        run_id = log_mlflow_run.fn(
            model=trained_model,
            x_test=x_test,
            y_test=y_test,
            model_path=model_path,
            tracking_uri=tracking_uri,
            experiment_name="test-churn",
            registered_model_name="test-churn-classifier",
        )
        assert run_id is not None

        mlflow.set_tracking_uri(tracking_uri)
        run = mlflow.get_run(run_id)
        assert "accuracy" in run.data.metrics
        assert "f1_score" in run.data.metrics

        client = MlflowClient(tracking_uri=tracking_uri)
        model_artifacts = [a.path for a in client.list_artifacts(run_id, "model_artifacts")]
        eval_artifacts = [a.path for a in client.list_artifacts(run_id, "evaluation")]
        assert "model_artifacts/classifier.joblib" in model_artifacts
        assert "evaluation/classification_report.txt" in eval_artifacts
    finally:
        mlflow.set_tracking_uri(previous_uri)


def test_mlflow_ui_flow_and_cli(monkeypatch):
    calls: list[list[str]] = []

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    def fake_run(cmd, cwd=None, env=None, check=True, text=False, capture_output=False):
        calls.append(cmd)

    monkeypatch.setattr("churn_pipeline.tasks.subprocess.run", fake_run)

    # Unhealthy/missing MLflow container logs error and raises RuntimeError
    monkeypatch.setattr("churn_pipeline.tasks._is_http_healthy", lambda url: False)
    with pytest.raises(RuntimeError, match="failed healthcheck"):
        resolve_mlflow_tracking_uri()

    # Healthy MLflow container returns its URL without spawning anything
    monkeypatch.setattr("churn_pipeline.tasks._is_http_healthy", lambda url: True)
    url = mlflow_ui(port=5000)
    assert url == "http://127.0.0.1:5000"
    assert resolve_mlflow_tracking_uri() == "http://127.0.0.1:5000"
    assert calls == []

    # --no-container or explicit backend_store_uri runs local mlflow ui
    start_mlflow_ui.fn(backend_store_uri="sqlite:///custom.db", host="127.0.0.1", port=5050)
    pipeline_prefect.main(["--flow", "mlflow", "--no-container", "--port", "5001"])

    assert calls[0][-6:] == ["--backend-store-uri", "sqlite:///custom.db", "--host", "127.0.0.1", "--port", "5050"]
    assert calls[1][-6:] == ["--backend-store-uri", DEFAULT_MLFLOW_TRACKING_URI, "--host", "0.0.0.0", "--port", "5001"]
