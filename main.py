import argparse
import os
from pathlib import Path
import socket
import sys

# Allow running `python main.py` directly without installing the package
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_PREFECT_API_URL = "http://127.0.0.1:4200/api"


def _prefect_server_available(host: str = "127.0.0.1", port: int = 4200) -> bool:
    """Return True if a local Prefect server is already listening on host:port."""
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Customer Churn Prefect Pipeline Runner"
    )
    parser.add_argument(
        "--flow",
        choices=["train", "api", "serve", "cd", "mlflow"],
        default=None,
        help="Flow to execute: 'train', 'api', 'serve', 'cd', or 'mlflow'.",
    )
    parser.add_argument(
        "--mode",
        choices=["run", "serve"],
        default="run",
        help="Legacy flag when --flow is omitted: 'run' trains once; 'serve' starts the scheduled Prefect job.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Optional bind host for '--flow api' or '--flow mlflow' (defaults to 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Optional bind port for '--flow api' (8000) or '--flow mlflow' (5000).",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=None,
        help="MLflow tracking URI for '--flow train' (defaults to MLFLOW_TRACKING_URI or sqlite:///mlflow.db).",
    )
    parser.add_argument(
        "--backend-store-uri",
        default=None,
        help="Local MLflow backend store URI when running '--flow mlflow --no-container'.",
    )
    parser.add_argument(
        "--container",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the MLflow Docker container for '--flow mlflow' (default: True).",
    )
    parser.add_argument(
        "--cron",
        default="0 2 * * *",
        help="Cron expression used in 'serve' mode (default: '0 2 * * *' daily at 02:00).",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Optional interval in seconds for 'serve' mode (overrides --cron).",
    )
    parser.add_argument(
        "--run-immediately",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Execute the training flow immediately before starting the schedule (default: True).",
    )
    parser.add_argument(
        "--api-url",
        default=DEFAULT_PREFECT_API_URL,
        help=f"Prefect API URL used in 'serve' mode (default: {DEFAULT_PREFECT_API_URL}).",
    )
    parser.add_argument(
        "--image-name",
        default=None,
        help="Docker image name for '--flow cd' (defaults to IMAGE_NAME env var or 'fastapi-mlflow-app').",
    )
    parser.add_argument(
        "--tag",
        default="latest",
        help="Docker image tag for '--flow cd' (default: 'latest').",
    )
    parser.add_argument(
        "--docker-user",
        default=None,
        help="Optional Docker Hub username for '--flow cd' (tags as <user>/<image>:<tag>).",
    )
    parser.add_argument(
        "--push",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Push the image to Docker Hub during '--flow cd' (defaults to True when --docker-user is set).",
    )
    parser.add_argument(
        "--container-name",
        default=None,
        help="Docker container name for '--flow cd' (default: 'fastapi-mlflow-container').",
    )
    parser.add_argument(
        "--host-port",
        type=int,
        default=8000,
        help="Host port mapped to the container for '--flow cd' (default: 8000).",
    )
    parser.add_argument(
        "--container-port",
        type=int,
        default=8000,
        help="Container port exposed by the app for '--flow cd' (default: 8000).",
    )
    parser.add_argument(
        "--detach",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the Docker container in detached mode for '--flow cd' (default: True).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    selected_flow = args.flow or ("serve" if args.mode == "serve" else "train")

    if selected_flow == "serve":
        os.environ.setdefault("PREFECT_API_URL", args.api_url)
    elif "PREFECT_API_URL" not in os.environ and _prefect_server_available():
        os.environ["PREFECT_API_URL"] = DEFAULT_PREFECT_API_URL

    from contextlib import nullcontext
    from prefect.settings import PREFECT_API_URL, get_current_settings, temporary_settings
    from churn_pipeline.flows import (
        api,
        cd,
        churn_training_flow,
        mlflow_ui,
        serve_scheduled_flows,
    )
    from churn_pipeline.tasks import DEFAULT_CONTAINER_NAME

    api_override = (
        temporary_settings({PREFECT_API_URL: os.environ["PREFECT_API_URL"]})
        if "PREFECT_API_URL" in os.environ and not get_current_settings().api.url
        else nullcontext()
    )

    with api_override:
        if selected_flow == "api":
            api(host=args.host, port=args.port)
        elif selected_flow == "mlflow":
            mlflow_ui(
                backend_store_uri=args.backend_store_uri,
                host=args.host,
                port=args.port,
                use_container=args.container,
            )
        elif selected_flow == "cd":
            cd(
                image_name=args.image_name,
                tag=args.tag,
                docker_user=args.docker_user,
                push=args.push,
                container_name=args.container_name or DEFAULT_CONTAINER_NAME,
                host_port=args.host_port,
                container_port=args.container_port,
                detach=args.detach,
            )
        elif selected_flow == "serve":
            serve_scheduled_flows(
                cron=args.cron,
                interval_seconds=args.interval,
                run_immediately=args.run_immediately,
                mlflow_tracking_uri=args.mlflow_tracking_uri,
            )
        else:
            churn_training_flow(mlflow_tracking_uri=args.mlflow_tracking_uri)


if __name__ == "__main__":
    main()
