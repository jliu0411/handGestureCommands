"""Retrain a gesture image classifier and log its outputs to MLflow."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import mlflow


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Training options such as --epochs and --learning-rate are "
        "passed to ml.training.train_image_classifier.",
        allow_abbrev=False,
    )
    parser.add_argument("--training-python", type=Path, required=True)
    parser.add_argument("--model", choices=("cnn", "mobilenet_v3_small"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--evaluate", action="store_true",
        help="Reload the checkpoint and evaluate on the held-out test split.",
    )
    args, training_options = parser.parse_known_args()

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        parser.error("Set MLFLOW_TRACKING_URI to your tracking server URL.")
    if args.output.exists():
        parser.error(f"Output path already exists: {args.output}. Choose a new path.")

    # Keep the virtual environment entry point when it is a symlink.
    training_python = str(args.training_python.absolute())
    dataset_options = ["--manifest", str(args.manifest), "--images", str(args.images)]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("hand-gesture-image-classifiers")

    with mlflow.start_run(run_name=args.output.name) as run:
        subprocess.run(
            [
                training_python, "-m", "ml.training.train_image_classifier",
                "--model", args.model, "--output", str(args.output),
                *dataset_options, *training_options,
            ],
            check=True,
        )

        checkpoint = args.output / "checkpoint.pt"
        history_path = args.output / "history.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))
        best_epoch = history["best_epoch"]
        mlflow.log_params({**history["config"], "selected_epoch": best_epoch})
        for row in history["epochs"]:
            metrics = {
                f"{split}_{metric}": row[split][metric]
                for split in ("train", "val")
                for metric in ("loss", "accuracy", "macro_f1")
            }
            mlflow.log_metrics(metrics, step=row["epoch"])

        best_validation = next(
            row["val"] for row in history["epochs"] if row["epoch"] == best_epoch
        )
        mlflow.log_metrics({
            "best_val_accuracy": best_validation["accuracy"],
            "best_val_macro_f1": best_validation["macro_f1"],
        })
        with checkpoint.open("rb") as file:
            mlflow.set_tag("checkpoint_sha256", hashlib.file_digest(file, "sha256").hexdigest())
        mlflow.log_artifact(str(checkpoint), "model")
        mlflow.log_artifact(str(history_path))

        if args.evaluate:
            subprocess.run(
                [
                    training_python, "-m", "ml.evaluation.evaluate_image_classifier",
                    "--run", str(args.output), *dataset_options,
                ],
                check=True,
            )
            evaluation_path = args.output / "evaluation.json"
            evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
            mlflow.log_metrics({
                "test_accuracy": evaluation["test"]["accuracy"],
                "test_macro_f1": evaluation["test"]["macro_f1"],
                "test_samples": evaluation["test"]["samples"],
            })
            mlflow.log_artifact(str(evaluation_path))
            mlflow.log_artifact(str(args.output / "training_curves.png"))

        print(f"MLflow run ID: {run.info.run_id}")


if __name__ == "__main__":
    main()
