"""Compare landmark scaling on a fixed split with identical Random Forest settings."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from ml.preprocessing.features import FEATURES, HandDetector
from ml.preprocessing.images import decode_image
from ml.training.train_random_forest import load_data


def extract_features(paths, image_root):
    scaled, unscaled = [], []
    detector = HandDetector()
    try:
        for path in paths:
            observation = detector.observe(decode_image((image_root / path).read_bytes()))
            if observation is None or observation.centered_features is None:
                raise ValueError(f"Could not reproduce landmark detection for {path}")
            scaled.append(observation.features)
            unscaled.append(observation.centered_features)
    finally:
        detector.close()
    return np.stack(scaled), np.stack(unscaled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()

    data_dir = args.runs / "data"
    data, _, digest = load_data(data_dir / "landmarks.csv")
    control = joblib.load(args.runs / "random-forest-control/random_forest.joblib")
    if digest != control["dataset_sha256"]:
        raise ValueError("Landmark data differs from the Random Forest control")

    tuning = data.loc[data["split"].isin(("train", "val"))]
    scaled, unscaled = extract_features(tuning["path"], args.images)
    np.testing.assert_allclose(scaled, tuning[FEATURES].to_numpy(), rtol=1e-6, atol=1e-7)
    train = tuning["split"].eq("train")
    val = tuning["split"].eq("val")
    output = args.runs / "landmark-normalization"
    output.mkdir(exist_ok=True)

    results = {}
    for name, features in (("scaled", scaled), ("unscaled", unscaled)):
        candidate = clone(control["model"]).fit(features[train], tuning.loc[train, "label"])
        actual = tuning.loc[val, "label"]
        predicted = candidate.predict(features[val])
        results[name] = {
            "seed": control["seed"],
            "parameters": candidate.get_params(),
            "validation_macro_f1": f1_score(actual, predicted, average="macro"),
            "validation_accuracy": accuracy_score(actual, predicted),
        }
    report = {
        "manifest_sha256": hashlib.sha256((data_dir / "manifest.csv").read_bytes()).hexdigest(),
        "landmarks_sha256": digest,
        "sklearn_version": sklearn.__version__,
        "results": results,
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
