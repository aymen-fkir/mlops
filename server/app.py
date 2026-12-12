from contextlib import asynccontextmanager
from pathlib import Path
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from server.config import get_server_host, get_server_port
from server.model import load_classifier_with_source
from server.routes import router


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Preload the classifier on startup if available."""
    try:
        model, source = load_classifier_with_source()
    except FileNotFoundError:
        model, source = None, "none"
    application.state.model = model
    application.state.model_source = source
    yield
    application.state.model = None
    application.state.model_source = "none"


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Customer Churn Prediction API",
        description="HTTP API exposing the trained customer churn classifier.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(router)
    return application


app = create_app()


def main() -> None:
    """Expose the FastAPI server using Uvicorn."""
    uvicorn.run(app, host=get_server_host(), port=get_server_port())


if __name__ == "__main__":
    main()
