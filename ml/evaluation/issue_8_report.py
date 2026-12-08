"""Rebuild the Issue #8 held-out figures and dashboard summary."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path(".cache/issue-8"))
    parser.add_argument("--figures", type=Path, default=Path("artifacts/figures/issue-8"))
    parser.add_argument("--metrics", type=Path, default=Path("artifacts/metrics/issue-8"))
    args = parser.parse_args()

    forest = read_json(args.runs / "random-forest/metrics/model_metrics.json")
    latency = read_json(args.runs / "model_latency.json")
    cnn = read_json(args.runs / "cnn/evaluation.json")
    mobilenet = read_json(args.runs / "mobilenet_v3_small/evaluation.json")
    if cnn["manifest_sha256"] != mobilenet["manifest_sha256"]:
        raise ValueError("Image models used different manifests")

    args.figures.mkdir(parents=True, exist_ok=True)
    args.metrics.mkdir(parents=True, exist_ok=True)
    evaluations = {
        "random_forest": ("Random Forest", "random-forest", forest, forest["labels"]),
    }
    for key, title, slug, evaluation in (
        ("cnn", "CNN", "cnn", cnn),
        ("mobilenet_v3_small", "MobileNet baseline", "mobilenet-baseline", mobilenet),
    ):
        labels = sorted(evaluation["class_to_idx"], key=evaluation["class_to_idx"].get)
        evaluations[key] = (title, slug, evaluation["test"], labels)
        copyfile(
            args.runs / key / "training_curves.png",
            args.figures / f"{slug}-training-curves.png",
        )

    test_images = latency["test_images"]
    summary = {
        "schema_version": 1,
        "dataset": "HaGRID",
        "split": "test",
        "test_images": test_images,
        "manifest_sha256": cnn["manifest_sha256"],
        "latency_protocol": {
            key: latency[key]
            for key in ("scope", "platform", "threads", "warmup_predictions_per_model")
        },
        "models": {},
    }

    labels = forest["labels"]
    width = 0.24
    f1_figure, f1_axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for index, (key, (title, slug, metrics, model_labels)) in enumerate(evaluations.items()):
        if metrics["samples"] != test_images or set(model_labels) != set(labels):
            raise ValueError(f"{key}: test sample count or gesture labels differ")

        per_class = metrics["per_class"]
        summary["models"][key] = {
            "accuracy": metrics["accuracy"],
            "macro_precision": mean(per_class[label]["precision"] for label in model_labels),
            "macro_recall": mean(per_class[label]["recall"] for label in model_labels),
            "macro_f1": mean(per_class[label]["f1-score"] for label in model_labels),
            "labels": model_labels,
            "per_class": per_class,
            "confusion_matrix": metrics["confusion_matrix"],
            "latency": latency["models"][key],
        }

        figure, axis = plt.subplots(figsize=(7, 6), layout="constrained")
        display = ConfusionMatrixDisplay(
            np.asarray(metrics["confusion_matrix"], dtype=int), display_labels=model_labels
        )
        display.plot(ax=axis, cmap="Blues", colorbar=False, values_format="d")
        axis.set(title=f"{title} · {test_images} held-out images")
        figure.savefig(args.figures / f"{slug}-confusion-matrix.png", dpi=150)
        plt.close(figure)

        positions = [position + (index - 1) * width for position in range(len(labels))]
        f1_axis.bar(
            positions, [per_class[label]["f1-score"] for label in labels], width, label=title
        )

    f1_axis.set_xticks(range(len(labels)), labels)
    f1_axis.set(
        ylabel="F1 score",
        ylim=(0, 1.08),
        title=f"Per-gesture F1 on {test_images} held-out images",
    )
    f1_axis.legend()
    f1_figure.savefig(args.figures / "per-gesture-f1.png", dpi=150)
    plt.close(f1_figure)

    output = args.metrics / "summary.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote six figures and {output} for {test_images} test images")


if __name__ == "__main__":
    main()
