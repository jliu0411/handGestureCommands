"""Retrain the landmark classifier and log its outputs to MLflow."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import mlflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-python", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        parser.error("Set MLFLOW_TRACKING_URI to your tracking server URL.")

    output = args.output
    checkpoint = output / "random_forest.joblib"
    validation = output / "validation"
    figures = output / "figures"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("hand-gesture-random-forest")
    try:
        output.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"Output path already exists: {output}. Choose a new path.")

    with mlflow.start_run(run_name=output.name) as run:
        subprocess.run(
            [
                str(args.training_python.absolute()),
                "-m", "ml.training.train_random_forest",
                "--data", str(args.data),
                "--model", str(checkpoint),
                "--output", str(validation),
                "--figures", str(figures),
                "--seed", str(args.seed),
            ],
            check=True,
        )

        report = json.loads(
            (validation / "model_metrics.json").read_text(encoding="utf-8")
        )
        selection = report["selection"]
        training = selection["training_metrics"]
        mlflow.log_params({
            **report["model_params"],
            "seed": selection["seed"],
            "dataset_sha256": selection["dataset_sha256"],
            "training_samples": selection["training_samples"],
            "validation_samples": report["samples"],
        })
        mlflow.set_tag("model_id", report["model_id"])
        mlflow.log_metrics({
            "train_accuracy": training["accuracy"],
            "train_macro_f1": training["macro_f1"],
            "val_accuracy": report["accuracy"],
            "val_macro_f1": report["macro"]["f1-score"],
        })
        mlflow.log_artifact(str(checkpoint), "model")
        mlflow.log_artifacts(str(validation), "validation")
        mlflow.log_artifacts(str(figures), "figures")
        print(f"MLflow run ID: {run.info.run_id}")


if __name__ == "__main__":
    main()
