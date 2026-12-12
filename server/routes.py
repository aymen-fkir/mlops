from fastapi import APIRouter, Request

from server.config import get_model_path
from server.model import get_loaded_model, predict_churn
from server.schemas import HealthResponse, PredictRequest, PredictResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Report server and model readiness."""
    model = getattr(request.app.state, "model", None)
    model_source = getattr(request.app.state, "model_source", "local")
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        model_path=str(get_model_path()),
        model_source=model_source,
    )


@router.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Predict customer churn probability and binary label."""
    model = get_loaded_model(request)
    return predict_churn(model=model, payload=payload)
