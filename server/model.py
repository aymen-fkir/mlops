from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
import joblib
import pandas as pd

from server.config import (
    FEATURE_COLUMNS,
    get_mlflow_model_uri,
    get_mlflow_tracking_uri,
    get_model_path,
)
from server.schemas import PredictRequest, PredictResponse


def _load_from_mlflow(model_uri: str) -> Any:
    """Load a scikit-learn classifier from an MLflow tracking server or artifact URI."""
    import mlflow
    import mlflow.sklearn

    tracking_uri = get_mlflow_tracking_uri()
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    return mlflow.sklearn.load_model(model_uri)


def load_classifier_with_source(
    model_path: Path | None = None,
) -> tuple[Any, str]:
    """Load the classifier from MLflow (when configured) or fall back to local joblib."""
    mlflow_uri = get_mlflow_model_uri()
    if model_path is None and mlflow_uri:
        try:
            return _load_from_mlflow(mlflow_uri), f"mlflow:{mlflow_uri}"
        except Exception as exc:
            local_path = get_model_path()
            if not local_path.exists():
                raise FileNotFoundError(
                    f"Failed to load MLflow model '{mlflow_uri}' ({exc}) and local model not found: {local_path}"
                ) from exc

    path = model_path or get_model_path()
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path), "local"


def load_classifier(model_path: Path | None = None) -> Any:
    """Load a serialized classifier from MLflow or local disk."""
    model, _ = load_classifier_with_source(model_path=model_path)
    return model


def get_loaded_model(request: Request) -> Any:
    """Return the cached classifier from app state, loading it lazily if needed."""
    model = getattr(request.app.state, "model", None)
    if model is not None:
        return model

    try:
        model, source = load_classifier_with_source()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    request.app.state.model = model
    request.app.state.model_source = source
    return model


def predict_churn(model: Any, payload: PredictRequest) -> PredictResponse:
    """Run churn inference for a single validated request payload."""
    features = pd.DataFrame([payload.model_dump()], columns=FEATURE_COLUMNS)
    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0][1])
    return PredictResponse(
        prediction=prediction,
        churn=bool(prediction),
        probability=probability,
    )
