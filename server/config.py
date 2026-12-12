import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from churn_pipeline.tasks import DEFAULT_MODEL_PATH, GENDER_MAP

FEATURE_COLUMNS = [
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

GENDER_LOOKUP: dict[str, int] = {
    **{key.lower(): value for key, value in GENDER_MAP.items()},
    "0": 0,
    "1": 1,
}


def get_model_path() -> Path:
    """Resolve the classifier artifact path from MODEL_PATH or the default location."""
    return Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def get_mlflow_tracking_uri() -> str | None:
    """Return the configured MLflow tracking URI, if any."""
    return os.getenv("MLFLOW_TRACKING_URI") or None


def get_mlflow_model_uri() -> str | None:
    """Return the configured MLflow model URI (e.g. models:/churn-classifier/latest), if any."""
    return os.getenv("MLFLOW_MODEL_URI") or None


def get_server_host() -> str:
    """Return the bind host for exposing the HTTP server."""
    return os.getenv("HOST", "0.0.0.0")


def get_server_port() -> int:
    """Return the bind port for exposing the HTTP server."""
    return int(os.getenv("PORT", "8000"))
