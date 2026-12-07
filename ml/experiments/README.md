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
