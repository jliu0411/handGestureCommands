# Reproduce Issue #7

Run from the repository root in a Python 3.11 environment with
`backend/requirements.txt` and `ml/requirements-image.txt` installed. Use a new
run directory for a clean reproduction. The reported runs used Linux x86-64,
PyTorch 2.9.1 CPU, scikit-learn 1.6.1 and seed 42.

```bash
set -e
RUNS=.cache/issue-7-reproduction
IMAGES=datasets/raw/hagrid-export_100_images
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

python -m ml.preprocessing.prepare --hagrid-subset 100 --seed 42 --output "$RUNS/data"
python -m ml.training.train_random_forest \
  --data "$RUNS/data/landmarks.csv" --model "$RUNS/random-forest-control/random_forest.joblib" \
  --output "$RUNS/random-forest-control/validation" \
  --figures "$RUNS/random-forest-control/figures" --seed 42

train_image() {
  local run="$1" model="$2"
  shift 2
  python -m ml.training.train_image_classifier \
    --model "$model" --manifest "$RUNS/data/manifest.csv" --images "$IMAGES" \
    --output "$RUNS/$run" --epochs 20 --seed 42 --device cpu "$@"
}

train_image cnn-control cnn
train_image mobilenet-control mobilenet_v3_small
train_image mobilenet-no-augmentation mobilenet_v3_small --no-augmentation
train_image mobilenet-160px mobilenet_v3_small --image-size 160
train_image mobilenet-frozen mobilenet_v3_small --freeze-backbone
train_image mobilenet-lr-1e-4 mobilenet_v3_small --learning-rate 1e-4
train_image mobilenet-lr-1e-3 mobilenet_v3_small --learning-rate 1e-3
train_image mobilenet-batch-8 mobilenet_v3_small --batch-size 8
train_image mobilenet-batch-32 mobilenet_v3_small --batch-size 32
train_image mobilenet-combined mobilenet_v3_small --learning-rate 1e-3 --batch-size 8

python -m ml.experiments.landmark_normalization --runs "$RUNS" --images "$IMAGES"
python -m ml.experiments.issue_7_report --runs "$RUNS" \
  --metrics "$RUNS/report/metrics" --figures "$RUNS/report/figures"
```

The validation report records the manifest digest and the selected model. Compare the
digest and split sizes with the [published results](../../artifacts/metrics/issue-7/comparison.json)
before comparing exact scores. MediaPipe filtering can yield a different accepted set on
another platform. Keep one manifest for every run in the comparison.

After confirming that the report selected `random-forest-control`, reproduce its
held-out evaluation:

```bash
python -m ml.evaluation.evaluate \
  --data "$RUNS/data/landmarks.csv" \
  --model "$RUNS/random-forest-control/random_forest.joblib" \
  --output "$RUNS/report/metrics/final-test" --figures "$RUNS/report/figures/final-test"
```

# Track retraining with MLflow

Run from the repository root with Python 3.11. The tracking server and wrappers
use a dedicated environment. The wrappers invoke the training interpreter
provided by `--training-python`, so the training environment can keep the
protobuf version required by MediaPipe. An existing compatible environment can
be used in place of either one below.

## Start the tracking server

```bash
python3.11 -m venv .venv-mlflow
.venv-mlflow/bin/python -m pip install -r ml/requirements-tracking.txt
mkdir -p .cache/issue-11

.venv-mlflow/bin/mlflow server \
  --backend-store-uri sqlite:///.cache/issue-11/mlflow.db \
  --artifacts-destination .cache/issue-11/mlartifacts \
  --host 127.0.0.1 --port 5000
```

Leave the server running and open the [MLflow dashboard](http://127.0.0.1:5000).
Run the rest of the commands in another terminal.

## Prepare one dataset split

```bash
python3.11 -m venv .venv-training
.venv-training/bin/python -m pip install -r backend/requirements.txt
.venv-training/bin/python -m pip install -r ml/requirements-image.txt
.venv-training/bin/python -m pip check

tracking_python=.venv-mlflow/bin/python
training_python=.venv-training/bin/python
data=datasets/processed
images=datasets/raw/hagrid-export_100_images
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

"$training_python" -m ml.preprocessing.prepare \
  --hagrid-subset 100 --seed 42 --output "$data"
```

If you already have matching `landmarks.csv`, `metadata.json`, `manifest.csv`,
and the raw images, reuse them and skip preparation. Install the image
requirements only if you are running CNN or MobileNet.

## Retrain and compare Random Forest runs

```bash
batch_id=$(date +%Y%m%d-%H%M%S)
for seed in 42 43; do
  "$tracking_python" -m ml.experiments.retrain_random_forest \
    --training-python "$training_python" --data "$data/landmarks.csv" \
    --output ".cache/issue-11/rf-${seed}-$batch_id" --seed "$seed" || break
done
```

In **hand-gesture-random-forest**, select both runs and confirm the dataset
fingerprints match. Compare validation macro F1 and accuracy. Each run has the
training scores, selected model parameters, model ID, checkpoint, validation
report, and confusion matrix.

Select a checkpoint using validation results, then run the held-out evaluator.
For example, if seed 43 was selected, set the path and use the MLflow run ID
printed by the wrapper.

```bash
run_dir=".cache/issue-11/rf-43-$batch_id"
run_id=REPLACE_WITH_SELECTED_MLFLOW_RUN_ID

"$training_python" -m ml.evaluation.evaluate \
  --data "$data/landmarks.csv" --model "$run_dir/random_forest.joblib" \
  --output "$run_dir/test" --figures "$run_dir/figures" &&
"$tracking_python" - "$run_id" "$run_dir" <<'PY'
import json
from pathlib import Path
import sys

from mlflow import MlflowClient

run_id, run_dir = sys.argv[1], Path(sys.argv[2])
report = json.loads((run_dir / "test/model_metrics.json").read_text(encoding="utf-8"))
client = MlflowClient()
if client.get_run(run_id).data.tags["model_id"] != report["model_id"]:
    raise SystemExit("The evaluated checkpoint does not match the MLflow run.")
client.log_metric(run_id, "test_accuracy", report["accuracy"])
client.log_metric(run_id, "test_macro_f1", report["macro"]["f1-score"])
client.log_metric(run_id, "test_samples", report["samples"])
client.log_artifacts(run_id, str(run_dir / "test"), "test")
client.log_artifacts(run_id, str(run_dir / "figures/test"), "figures/test")
PY
```

Verify the selected checkpoint with FastAPI.

```bash
GESTURE_MODEL_PATH="$run_dir/random_forest.joblib" \
GESTURE_METRICS_DIR="$run_dir" \
"$training_python" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

In another terminal, verify that `/health` reports `model_ready: true` and that
`/models` returns the same model ID as MLflow. Send a known gesture JPEG to check
inference.

```bash
curl -fsS http://127.0.0.1:8001/health
curl -fsS http://127.0.0.1:8001/models
curl -fsS -H 'Content-Type: image/jpeg' \
  --data-binary @path/to/gesture.jpg http://127.0.0.1:8001/predict
```

## Retrain and compare image classifiers

```bash
batch_id=$(date +%Y%m%d-%H%M%S)
for model in cnn mobilenet_v3_small; do
  "$tracking_python" -m ml.experiments.retrain_image_classifier \
    --training-python "$training_python" --model "$model" \
    --manifest "$data/manifest.csv" --images "$images" \
    --output ".cache/issue-11/$model-$batch_id" \
    --epochs 20 --seed 42 --device cpu || break
done
```

In **hand-gesture-image-classifiers**, use `best_val_macro_f1` to compare
selected checkpoints trained on the same manifest. Each run logs training and
validation curves, training configuration, the selected epoch, and the
checkpoint with its SHA-256 digest. Add `--evaluate` when running a chosen
configuration to reload the checkpoint and log its held-out report and plot to
that same run. For a wiring check, use `--epochs 1 --image-size 64` in a fresh
output directory.
