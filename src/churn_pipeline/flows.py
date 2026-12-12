from datetime import timedelta
from pathlib import Path

from prefect import flow, serve

from churn_pipeline.tasks import (
    DEFAULT_CONTAINER_NAME,
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    build_docker_image,
    evaluate_model,
    log_mlflow_run,
    prepare_data,
    push_docker_image,
    run_docker_container,
    save_model,
    start_api,
    start_mlflow_ui,
    train_model,
)


@flow(
    name="churn-training-flow",
    description="Load churn data, train RandomForestClassifier, evaluate, and save model.",
    log_prints=True,
)
def churn_training_flow(
    data_path: Path | str = DEFAULT_DATA_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    n_estimators: int = 100,
    random_state: int = 42,
    mlflow_tracking_uri: str | None = None,
) -> tuple[Path, float]:
    """End-to-end Prefect flow for customer churn model training."""
    x_train, x_test, y_train, y_test = prepare_data(data_path=data_path)
    model = train_model(
        x_train=x_train,
        y_train=y_train,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    accuracy = evaluate_model(model=model, x_test=x_test, y_test=y_test)
    saved_path = save_model(model=model, model_path=model_path)
    log_mlflow_run(
        model=model,
        x_test=x_test,
        y_test=y_test,
        n_estimators=n_estimators,
        random_state=random_state,
        model_path=saved_path,
        tracking_uri=mlflow_tracking_uri,
    )
    print(f"Training complete. Accuracy={accuracy * 100:.2f}%, Model={saved_path}")
    return saved_path, accuracy


def build_scheduled_deployments(
    cron: str | None = "0 2 * * *",
    interval_seconds: int | None = None,
    mlflow_tracking_uri: str | None = None,
):
    """Build Prefect deployment(s) for scheduled churn model retraining."""
    schedule_kwargs = (
        {"interval": timedelta(seconds=interval_seconds)}
        if interval_seconds is not None
        else {"cron": cron}
    )
    parameters = (
        {"mlflow_tracking_uri": mlflow_tracking_uri}
        if mlflow_tracking_uri is not None
        else None
    )
    training_deployment = churn_training_flow.to_deployment(
        name="scheduled-churn-training",
        description="Scheduled retraining of the customer churn RandomForest model.",
        tags=["churn", "ml", "training"],
        parameters=parameters,
        **schedule_kwargs,
    )
    return [training_deployment]


def serve_scheduled_flows(
    cron: str | None = "0 2 * * *",
    interval_seconds: int | None = None,
    run_immediately: bool = True,
    mlflow_tracking_uri: str | None = None,
) -> None:
    """Run the training flow immediately (by default), then serve scheduled deployment(s)."""
    if run_immediately:
        churn_training_flow(mlflow_tracking_uri=mlflow_tracking_uri)

    deployments = build_scheduled_deployments(
        cron=cron,
        interval_seconds=interval_seconds,
        mlflow_tracking_uri=mlflow_tracking_uri,
    )
    serve(*deployments)


@flow(
    name="api",
    description="Launch the FastAPI customer churn prediction server.",
    log_prints=True,
)
def api(host: str | None = None, port: int | None = None) -> None:
    """Prefect flow for launching the FastAPI prediction server."""
    start_api(host=host, port=port)


@flow(
    name="cd",
    description="Build, optionally push to Docker Hub, and run the FastAPI Docker container.",
    log_prints=True,
)
def cd(
    image_name: str | None = None,
    tag: str = "latest",
    docker_user: str | None = None,
    push: bool | None = None,
    container_name: str = DEFAULT_CONTAINER_NAME,
    host_port: int = 8000,
    container_port: int = 8000,
    detach: bool = True,
) -> tuple[str, str]:
    """Continuous delivery flow to build, optionally push, and run the Docker container."""
    image_ref = build_docker_image(image_name=image_name, tag=tag)
    should_push = push if push is not None else bool(docker_user)
    if should_push:
        image_ref = push_docker_image(
            image_name=image_name,
            tag=tag,
            docker_user=docker_user,
        )
    container_id = run_docker_container(
        image_ref=image_ref,
        container_name=container_name,
        host_port=host_port,
        container_port=container_port,
        detach=detach,
    )
    return image_ref, container_id


@flow(
    name="mlflow",
    description="Start the MLflow tracking container (or local MLflow UI).",
    log_prints=True,
)
def mlflow_ui(
    backend_store_uri: str | None = None,
    host: str | None = None,
    port: int | None = None,
    use_container: bool = True,
) -> str | None:
    """Prefect flow for launching the MLflow container or local web UI."""
    return start_mlflow_ui(
        backend_store_uri=backend_store_uri,
        host=host,
        port=port,
        use_container=use_container,
    )
