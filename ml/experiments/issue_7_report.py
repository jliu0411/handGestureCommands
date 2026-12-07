"""Collect Issue #7 validation results and select a model before test evaluation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ml.data.image_transforms import IMAGE_SIZE
from ml.evaluation.evaluate_image_classifier import plot_history


IMAGE_RUNS = {
    "cnn-control": "Custom CNN",
    "mobilenet-control": "MobileNet control",
    "mobilenet-no-augmentation": "No augmentation",
    "mobilenet-160px": "160 px input",
    "mobilenet-frozen": "Frozen backbone",
    "mobilenet-lr-1e-4": "Learning rate 0.0001",
    "mobilenet-lr-1e-3": "Learning rate 0.001",
    "mobilenet-batch-8": "Batch size 8",
    "mobilenet-batch-32": "Batch size 32",
    "mobilenet-combined": "Combined tuning settings",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validation_key(row):
    return row["validation_macro_f1"], row["validation_accuracy"]


def collect_image_run(runs, name, label, digest):
    history = read_json(runs / name / "history.json")
    config = {
        "image_size": IMAGE_SIZE,
        "augmentation": True,
        "freeze_backbone": False,
        **history["config"],
    }
    if config["manifest_sha256"] != digest:
        raise ValueError(f"{name} used a different manifest")
    selected = history["epochs"][history["best_epoch"] - 1]
    return {
        "run": name,
        "label": label,
        "model": config["architecture"],
        "best_epoch": selected["epoch"],
        "validation_macro_f1": selected["val"]["macro_f1"],
        "validation_accuracy": selected["val"]["accuracy"],
        "config": config,
    }


def collect_landmark_runs(runs, manifest_digest, landmarks_digest):
    control = read_json(runs / "random-forest-control/validation/model_metrics.json")
    normalization = read_json(runs / "landmark-normalization/results.json")
    if (
        normalization["manifest_sha256"] != manifest_digest
        or normalization["landmarks_sha256"] != landmarks_digest
        or control["selection"]["dataset_sha256"] != landmarks_digest
    ):
        raise ValueError("Random Forest and normalization results must use the same dataset")
    scaled = normalization["results"]["scaled"]
    if not (
        math.isclose(scaled["validation_macro_f1"], control["macro"]["f1-score"])
        and math.isclose(scaled["validation_accuracy"], control["accuracy"])
    ):
        raise ValueError("Paired scaled landmark run did not reproduce the control")
    return [
        {
            "run": run,
            "label": label,
            "model": "random_forest",
            "validation_macro_f1": result["validation_macro_f1"],
            "validation_accuracy": result["validation_accuracy"],
            "config": {
                "normalization": mode,
                "seed": result["seed"],
                "parameters": result["parameters"],
                "sklearn_version": normalization["sklearn_version"],
            },
        }
        for mode, run, label, result in (
            ("scaled", "random-forest-control", "Landmark Random Forest", scaled),
            ("unscaled", "landmark-unscaled", "Landmarks without scaling",
             normalization["results"]["unscaled"]),
        )
    ], control["selection"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, default=Path("artifacts/metrics/issue-7"))
    parser.add_argument("--figures", type=Path, default=Path("artifacts/figures/issue-7"))
    args = parser.parse_args()

    data_dir = args.runs / "data"
    manifest_path = data_dir / "manifest.csv"
    landmarks_path = data_dir / "landmarks.csv"
    keys = ["path", "label", "subject_id", "split"]
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    manifest = manifest.loc[manifest["status"].eq("ok"), keys]
    landmarks = pd.read_csv(landmarks_path, dtype=str, keep_default_na=False, usecols=keys)
    pd.testing.assert_frame_equal(
        manifest.sort_values("path", ignore_index=True),
        landmarks[keys].sort_values("path", ignore_index=True),
    )
    manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    landmarks_digest = hashlib.sha256(landmarks_path.read_bytes()).hexdigest()
    landmark_runs, forest_sweep = collect_landmark_runs(args.runs, manifest_digest, landmarks_digest)
    image_runs = [
        collect_image_run(args.runs, name, label, manifest_digest)
        for name, label in IMAGE_RUNS.items()
    ]
    rows = landmark_runs + image_runs
    winner = max(rows, key=validation_key)
    report = {
        "manifest_sha256": manifest_digest,
        "split_sizes": manifest["split"].value_counts().to_dict(),
        "selection_rule": "Highest validation macro F1, then validation accuracy; exact ties keep the control.",
        "selected_run": winner["run"],
        "random_forest_parameter_sweep": forest_sweep,
        "runs": rows,
    }
    args.metrics.mkdir(parents=True, exist_ok=True)
    (args.metrics / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    args.figures.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    values = [row["validation_macro_f1"] * 100 for row in rows]
    bars = axis.barh([row["label"] for row in rows], values, color="#345e83")
    axis.bar_label(bars, fmt="%.1f%%", padding=4)
    axis.invert_yaxis()
    axis.set(xlim=(0, 108), xlabel="Validation macro F1 (%)")
    figure.savefig(args.figures / "validation-comparison.png", dpi=150)
    plt.close(figure)
    best_image = max(image_runs, key=validation_key)
    plot_history(read_json(args.runs / best_image["run"] / "history.json"),
                 args.figures / "best-image-training.png")
    print(f"Selected {winner['label']} with validation macro F1 {winner['validation_macro_f1']:.2%}")


if __name__ == "__main__":
    main()
