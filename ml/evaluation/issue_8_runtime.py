"""Run the Issue #8 CPU benchmark or score saved webcam frames."""

import argparse
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

LABELS = ("palm", "fist", "like", "dislike", "peace", "point")
CONDITIONS = ("normal_light", "dim_light")
IMAGE_MODELS = ("cnn", "mobilenet_v3_small")


def write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def load_image_model(runs, name):
    import torch

    from ml.data.image_transforms import IMAGE_SIZE, build_image_transform
    from ml.models.image_classifiers import build_image_model

    path = runs / name / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    classes = checkpoint["class_to_idx"]
    model = build_image_model(config["architecture"], len(classes)).eval()
    model.load_state_dict(checkpoint["state_dict"])
    transform = build_image_transform(image_size=config.get("image_size", IMAGE_SIZE))
    return model, classes, transform, path


def measure(predict, inputs, checkpoint):
    import numpy as np

    for sample in inputs[:10]:
        predict(sample)
    timings = []
    for _ in range(3):
        for sample in inputs:
            start = perf_counter_ns()
            predict(sample)
            timings.append((perf_counter_ns() - start) / 1_000_000)
    return {
        "timed_predictions": len(timings),
        "median_ms": round(float(np.median(timings)), 3),
        "p95_ms": round(float(np.percentile(timings, 95)), 3),
        "checkpoint_bytes": checkpoint.stat().st_size,
    }


def benchmark(args):
    import joblib
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits

    from ml.data.image_dataset import GestureImageDataset, load_image_splits

    features = json.loads(subprocess.check_output(
        [
            str(args.forest_python.absolute()), "-c",
            "import json\n"
            "from ml.preprocessing.features import FEATURES\n"
            "print(json.dumps(list(FEATURES)))",
        ],
        text=True,
    ))
    image_root = args.images.resolve()
    samples, expected_classes = load_image_splits(args.manifest, image_root)
    test = samples["test"]
    paths = [path.relative_to(image_root).as_posix() for path, _ in test]

    with args.landmarks.open(newline="", encoding="utf-8") as file:
        landmark_inputs = {
            Path(row["path"]).as_posix(): np.array(
                [[float(row[feature]) for feature in features]]
            )
            for row in csv.DictReader(file)
            if row["split"] == "test"
        }
    if len(paths) != 76 or set(paths) != set(landmark_inputs):
        raise ValueError("Expected the same 76 test paths for every model")

    results = {}
    torch.set_num_threads(1)
    with threadpool_limits(limits=1), torch.inference_mode():
        forest = joblib.load(args.forest)["model"]
        results["random_forest"] = measure(
            forest.predict, [landmark_inputs[path] for path in paths], args.forest
        )
        for name in IMAGE_MODELS:
            model, classes, transform, path = load_image_model(args.runs, name)
            if classes != expected_classes:
                raise ValueError(f"{name}: checkpoint class mapping differs from the manifest")
            dataset = GestureImageDataset(test, transform)
            inputs = [dataset[index][0].unsqueeze(0) for index in range(len(dataset))]
            results[name] = measure(
                lambda sample: model(sample).argmax(dim=1).item(), inputs, path
            )

    return {
        "scope": "Prepared input to predicted class, single-image CPU inference",
        "platform": platform.platform(),
        "threads": 1,
        "warmup_predictions_per_model": 10,
        "test_images": len(paths),
        "models": results,
    }


def webcam_paths(root):
    paths = [
        root / condition / label / f"{attempt:02d}.jpg"
        for condition in CONDITIONS
        for label in LABELS
        for attempt in (1, 2)
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing webcam frames:\n" + "\n".join(missing))
    return paths


def webcam_forest(args):
    import cv2
    import joblib

    from ml.preprocessing.features import HandDetector

    paths = webcam_paths(args.webcam)
    model = joblib.load(args.forest)["model"]
    detector = HandDetector()
    predictions = []
    try:
        for path in paths:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Could not decode {path}")
            features = detector.extract(frame)
            if features is None:
                predictions.append("no_hand")
            else:
                probabilities = model.predict_proba(features.reshape(1, -1))[0]
                predictions.append(str(model.classes_[int(probabilities.argmax())]))
    finally:
        detector.close()
    return predictions


def score_webcam(args):
    import torch
    from sklearn.metrics import f1_score

    from ml.data.image_dataset import GestureImageDataset

    paths = webcam_paths(args.webcam)
    forest = json.loads(subprocess.check_output(
        [
            str(args.forest_python.absolute()), "-m", "ml.evaluation.issue_8_runtime",
            "webcam-forest", "--webcam", str(args.webcam), "--forest", str(args.forest),
        ],
        text=True,
    ))
    expected = [path.parent.name for path in paths]
    groups = {
        "overall": list(range(len(paths))),
        **{
            condition: [
                index for index, path in enumerate(paths)
                if path.parent.parent.name == condition
            ]
            for condition in CONDITIONS
        },
    }
    predictions = {"random_forest": forest}

    torch.set_num_threads(1)
    with torch.inference_mode():
        for name in IMAGE_MODELS:
            model, classes, transform, _ = load_image_model(args.runs, name)
            model_labels = sorted(classes, key=classes.get)
            samples = [(path, classes[label]) for path, label in zip(paths, expected, strict=True)]
            dataset = GestureImageDataset(samples, transform)
            predictions[name] = [
                model_labels[int(model(dataset[index][0].unsqueeze(0)).argmax(dim=1).item())]
                for index in range(len(dataset))
            ]

    results = {}
    for name, guesses in predictions.items():
        results[name] = {}
        for group, indices in groups.items():
            actual = [expected[index] for index in indices]
            predicted = [guesses[index] for index in indices]
            correct = sum(label == guess for label, guess in zip(actual, predicted, strict=True))
            results[name][group] = {
                "frames": len(indices),
                "correct": correct,
                "accuracy": correct / len(indices),
                "macro_f1": float(f1_score(
                    actual, predicted, labels=sorted(LABELS), average="macro", zero_division=0
                )),
                "no_hand": predicted.count("no_hand"),
            }

    return {
        "protocol": "Independent saved webcam frames, top-label prediction, no confidence threshold",
        "frames": len(paths),
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("latency", "webcam", "webcam-forest"))
    parser.add_argument("--runs", type=Path, default=Path(".cache/issue-8"))
    parser.add_argument("--forest", type=Path, default=Path(".cache/issue-5/random_forest.joblib"))
    parser.add_argument("--forest-python", type=Path, default=Path(".venv-py311/bin/python"))
    parser.add_argument("--manifest", type=Path, default=Path("datasets/processed/manifest.csv"))
    parser.add_argument("--landmarks", type=Path, default=Path("datasets/processed/landmarks.csv"))
    parser.add_argument("--images", type=Path, default=Path("datasets/raw/hagrid-export_100_images"))
    parser.add_argument("--webcam", type=Path, default=Path(".cache/issue-8/webcam"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.mode == "webcam-forest":
        print(json.dumps(webcam_forest(args)))
    elif args.mode == "latency":
        write_json(args.output or args.runs / "model_latency.json", benchmark(args))
    else:
        write_json(
            args.output or Path("artifacts/metrics/issue-8/webcam.json"),
            score_webcam(args),
        )


if __name__ == "__main__":
    main()
