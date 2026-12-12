"""Prefect pipeline entrypoint exposing training, API, MLflow UI, scheduled serving, and CD flows."""

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# TASKS
from churn_pipeline.tasks import (  # noqa: E402
    build_docker_image,
    evaluate_model,
    load_model,
    log_mlflow_run,
    prepare_data,
    push_docker_image,
    run_docker_container,
    save_model,
    start_api,
    start_mlflow_ui,
    train_model,
)

# FLOWS
from churn_pipeline.flows import (  # noqa: E402
    api,
    cd,
    churn_training_flow,
    mlflow_ui,
    serve_scheduled_flows,
)
from main import main  # noqa: E402

__all__ = [
    "api",
    "build_docker_image",
    "cd",
    "churn_training_flow",
    "evaluate_model",
    "load_model",
    "log_mlflow_run",
    "main",
    "mlflow_ui",
    "prepare_data",
    "push_docker_image",
    "run_docker_container",
    "save_model",
    "serve_scheduled_flows",
    "start_api",
    "start_mlflow_ui",
    "train_model",
]

if __name__ == "__main__":
    main()
