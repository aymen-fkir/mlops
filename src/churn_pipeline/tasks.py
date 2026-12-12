import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

import joblib
import pandas as pd
from prefect import get_run_logger, task
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "Churn_Modelling.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "classifier.joblib"
DEFAULT_MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
DEFAULT_MLFLOW_TRACKING_URI = f"sqlite:///{DEFAULT_MLFLOW_DB_PATH}"
DEFAULT_MLFLOW_PORT = 5000
DEFAULT_MLFLOW_CONTAINER_URL = f"http://127.0.0.1:{DEFAULT_MLFLOW_PORT}"
DEFAULT_DOCKER_IMAGE = "fastapi-mlflow-app"
DEFAULT_CONTAINER_NAME = "fastapi-mlflow-container"

GENDER_MAP = {"Female": 0, "Male": 1}
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname", "Geography", "Exited"]


def _log_info(message: str) -> None:
    """Log info via Prefect run logger when active, falling back to stdout."""
    try:
        get_run_logger().info(message)
    except Exception:
        print(message)


def _log_error(message: str) -> None:
    """Log error via Prefect run logger when active, falling back to stderr."""
    try:
        get_run_logger().error(message)
    except Exception:
        print(message, file=sys.stderr)


def _run_docker_command(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Execute a Docker CLI command and log its invocation."""
    cmd = ["docker", *args]
    _log_info(f"Running command: {' '.join(cmd)}")
    try:
        return subprocess.run(cmd, check=check, text=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        if exc.stderr:
            _log_info(f"Docker command failed: {exc.stderr.strip()}")
        raise


def resolve_image_name(image_name: str | None = None) -> str:
    """Resolve Docker image name from argument, IMAGE_NAME env var, or default."""
    return image_name or os.getenv("IMAGE_NAME", DEFAULT_DOCKER_IMAGE)


def format_image_ref(image_name: str, tag: str = "latest", docker_user: str | None = None) -> str:
    """Format a Docker image reference with optional Docker Hub username and tag."""
    repo = f"{docker_user}/{image_name}" if docker_user else image_name
    return f"{repo}:{tag}"


def _is_http_healthy(url: str) -> bool:
    """Return True if the HTTP health endpoint responds with 2xx."""
    try:
        with urllib.request.urlopen(url, timeout=0.5) as response:
            return 200 <= response.status < 300
    except Exception:
        return False


def ensure_mlflow_container(port: int = DEFAULT_MLFLOW_PORT) -> str:
    """Verify the MLflow container healthcheck and return its URL, or log and fail."""
    tracking_url = f"http://127.0.0.1:{port}"
    health_url = f"{tracking_url}/health"
    if _is_http_healthy(health_url):
        return tracking_url

    message = (
        f"MLflow container is not running or failed healthcheck at {health_url}. "
        "Start it first (e.g. 'docker compose up -d mlflow')."
    )
    _log_error(message)
    raise RuntimeError(message)


def resolve_mlflow_tracking_uri(tracking_uri: str | None = None) -> str:
    """Resolve MLflow tracking URI from arg, env var, or the MLflow container."""
    explicit_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
    if explicit_uri:
        return explicit_uri
    port = int(os.getenv("MLFLOW_PORT", str(DEFAULT_MLFLOW_PORT)))
    return ensure_mlflow_container(port=port)


@task(name="prepare-data", retries=2, retry_delay_seconds=5)
def prepare_data(
    data_path: Path | str = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load Churn_Modelling.csv, encode Gender, drop unused columns, and split train/test."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, got: {path.name}")

    df = pd.read_csv(path)
    df["Gender"] = df["Gender"].map(GENDER_MAP)
    if df["Gender"].isna().any():
        raise ValueError("Unexpected values found in 'Gender' column.")

    x = df.drop(columns=DROP_COLUMNS)
    y = df["Exited"]
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


@task(name="train-model")
def train_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train a RandomForestClassifier on the prepared training split."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
    )
    model.fit(x_train, y_train)
    return model


@task(name="evaluate-model")
def evaluate_model(
    model: RandomForestClassifier,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> float:
    """Evaluate the trained model and log accuracy, classification report, and confusion matrix."""
    y_pred = model.predict(x_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    _log_info(f"Accuracy: {accuracy * 100:.2f}%")
    _log_info(f"Classification Report:\n{report}")
    _log_info(f"Confusion Matrix:\n{matrix}")

    return accuracy


@task(name="save-model")
def save_model(
    model: RandomForestClassifier,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> Path:
    """Persist the trained model to disk with joblib."""
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


@task(name="load-model")
def load_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> RandomForestClassifier:
    """Load a joblib-serialized model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


@task(name="log-mlflow-run")
def log_mlflow_run(
    model: RandomForestClassifier,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    n_estimators: int = 100,
    random_state: int = 42,
    test_size: float = 0.2,
    model_path: Path | str | None = None,
    tracking_uri: str | None = None,
    experiment_name: str = "churn-prediction",
    registered_model_name: str = "churn-classifier",
) -> str:
    """Log hyperparameters, metrics, evaluation/model artifacts, and sklearn model to MLflow."""
    resolved_uri = resolve_mlflow_tracking_uri(tracking_uri)

    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(resolved_uri)
    mlflow.set_experiment(experiment_name)

    y_pred = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
    }
    report_text = classification_report(y_test, y_pred)

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "n_estimators": n_estimators,
                "random_state": random_state,
                "test_size": test_size,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            registered_model_name=registered_model_name,
        )

        if model_path is not None and Path(model_path).exists():
            mlflow.log_artifact(str(model_path), artifact_path="model_artifacts")

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_file = Path(tmp_dir) / "classification_report.txt"
            report_file.write_text(report_text, encoding="utf-8")
            mlflow.log_artifact(str(report_file), artifact_path="evaluation")

        run_id = run.info.run_id

    _log_info(f"Logged run '{run_id}' and registered '{registered_model_name}' to {resolved_uri}")
    return run_id


@task(name="start-mlflow-ui")
def start_mlflow_ui(
    backend_store_uri: str | None = None,
    host: str | None = None,
    port: int | None = None,
    use_container: bool = True,
) -> str | None:
    """Start the MLflow Docker container (default) or a local MLflow UI process."""
    bind_port = (
        port
        if port is not None
        else int(os.getenv("MLFLOW_PORT", str(DEFAULT_MLFLOW_PORT)))
    )
    if use_container and backend_store_uri is None:
        url = ensure_mlflow_container(port=bind_port)
        _log_info(f"MLflow container UI is running at {url}")
        return url

    store_uri = (
        backend_store_uri or os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_MLFLOW_TRACKING_URI
    )
    bind_host = host or os.getenv("MLFLOW_HOST", "0.0.0.0")

    cmd = [
        sys.executable,
        "-m",
        "mlflow",
        "ui",
        "--backend-store-uri",
        store_uri,
        "--host",
        bind_host,
        "--port",
        str(bind_port),
    ]
    _log_info(f"Starting MLflow UI on http://{bind_host}:{bind_port} (backend={store_uri})")
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
    return None


@task(name="start-api")
def start_api(host: str | None = None, port: int | None = None) -> None:
    """Launch the FastAPI prediction server with Uvicorn."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from server.app import app
    from server.config import get_server_host, get_server_port

    bind_host = host or get_server_host()
    bind_port = port if port is not None else get_server_port()

    _log_info(f"Starting FastAPI server on http://{bind_host}:{bind_port}")

    uvicorn.run(app, host=bind_host, port=bind_port)


@task(name="build-docker-image")
def build_docker_image(
    image_name: str | None = None,
    tag: str = "latest",
    context_dir: Path | str = PROJECT_ROOT,
) -> str:
    """Build the Docker image from the project Dockerfile."""
    resolved_name = resolve_image_name(image_name)
    image_ref = format_image_ref(resolved_name, tag=tag)
    _run_docker_command(["build", "-t", image_ref, str(context_dir)])
    _log_info(f"Built Docker image: {image_ref}")
    return image_ref


@task(name="push-docker-image")
def push_docker_image(
    image_name: str | None = None,
    tag: str = "latest",
    docker_user: str | None = None,
) -> str:
    """Tag (if docker_user is provided) and push the Docker image to Docker Hub."""
    resolved_name = resolve_image_name(image_name)
    source_ref = format_image_ref(resolved_name, tag=tag)
    target_ref = format_image_ref(resolved_name, tag=tag, docker_user=docker_user)

    if target_ref != source_ref:
        _run_docker_command(["tag", source_ref, target_ref])

    _run_docker_command(["push", target_ref])
    _log_info(f"Pushed Docker image: {target_ref}")
    return target_ref


@task(name="run-docker-container")
def run_docker_container(
    image_ref: str | None = None,
    container_name: str = DEFAULT_CONTAINER_NAME,
    host_port: int = 8000,
    container_port: int = 8000,
    detach: bool = True,
) -> str:
    """Run the FastAPI Docker container, replacing any existing container with the same name."""
    target_image = image_ref or format_image_ref(resolve_image_name())
    _run_docker_command(["rm", "-f", container_name], check=False)

    run_args = [
        "run",
        "-d" if detach else "--rm",
        "-p",
        f"{host_port}:{container_port}",
        "--name",
        container_name,
        target_image,
    ]
    result = _run_docker_command(run_args)
    container_id = result.stdout.strip() or container_name
    _log_info(f"Started Docker container '{container_name}' ({container_id}) from {target_image}")
    return container_id
