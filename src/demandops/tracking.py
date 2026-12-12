"""MLflow: one run per training, and the registry that says which version is in production."""

from __future__ import annotations

import logging

import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature

from .config import Config
from .data import FEATURES, TARGET
from .model import Trained

log = logging.getLogger(__name__)
ALIAS = "champion"
# MLflow saves with skops, which only loads types we declare: this is the tree class inside the forecaster.
TRUSTED = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def setup(config: Config) -> None:
    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment(config.experiment)


def log_training(config: Config, policy: str, month: str, model: Trained, promoted: bool, sample=None) -> int | None:
    """Record a training. When `sample` is given the model is stored and registered; returns its version."""
    with mlflow.start_run(run_name=f"{policy} {month}"):
        mlflow.set_tags(
            {
                "policy": policy,
                "month": month,
                "promoted": str(promoted),
                "fingerprint": config.fingerprint(),
            }
        )
        mlflow.log_params(
            {
                "max_iter": config.max_iter,
                "learning_rate": config.learning_rate,
                "max_leaf_nodes": config.max_leaf_nodes,
                "training_rows": model.rows,
                "trained_through": model.last_date,
            }
        )
        mlflow.log_metric("reference_mae", model.reference_mae)
        if sample is None:
            return None
        inputs = sample[FEATURES].astype(float)
        info = mlflow.sklearn.log_model(
            model.estimator,
            name="model",
            signature=infer_signature(inputs, model.predict(inputs)),
            registered_model_name=config.model_name,
            skops_trusted_types=TRUSTED,
            metadata={"trained_through": model.last_date, "target": TARGET},
        )
        return int(info.registered_model_version)


def promote(config: Config, version: int) -> None:
    """Point the `champion` alias at a version: this is what the API serves."""
    client = MlflowClient()
    client.set_registered_model_alias(config.model_name, ALIAS, version)


def champion_version(config: Config):
    return MlflowClient().get_model_version_by_alias(config.model_name, ALIAS)


def load_champion(config: Config):
    mlflow.set_tracking_uri(config.tracking_uri)
    version = champion_version(config)
    return mlflow.sklearn.load_model(f"models:/{config.model_name}@{ALIAS}"), version


def versions(config: Config) -> list[dict]:
    client = MlflowClient()
    champion = champion_version(config).version
    out = []
    for v in client.search_model_versions(f"name='{config.model_name}'"):
        run = client.get_run(v.run_id)
        out.append(
            {
                "version": int(v.version),
                "champion": str(v.version) == str(champion),
                "month": run.data.tags.get("month"),
                "policy": run.data.tags.get("policy"),
                "trained_through": run.data.params.get("trained_through"),
                "rows": int(run.data.params.get("training_rows", 0)),
                "reference_mae": run.data.metrics.get("reference_mae"),
                "run_id": v.run_id,
            }
        )
    return sorted(out, key=lambda r: r["version"])
