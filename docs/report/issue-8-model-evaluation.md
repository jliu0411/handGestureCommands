# Issue #8 — Model Evaluation and Visualization

## Held-out HaGRID evaluation

The models were compared on the same 76 held-out image paths and labels from the
local subject-disjoint split. This split had 318 training and 85 validation images.
Issue #7 used a separate 79-image test split.

| Model | Test accuracy | Macro F1 | Checkpoint bytes | Median CPU latency | p95 CPU latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 98.68% | 99.04% | 218,359 | 9.311 ms | 11.416 ms |
| CNN | 18.42% | 16.71% | 256,821 | 15.525 ms | 21.945 ms |
| MobileNet baseline | 36.84% | 37.10% | 6,218,821 | 23.036 ms | 31.132 ms |

Baseline MobileNet was selected for the main comparison by validation macro F1
(46.63% versus 36.47% for the tuned run). The tuned model, trained with learning
rate 1e-3, scored 28.95% accuracy and 29.40% macro F1 on the held-out set.

Latency was measured on macOS arm64 from prepared input to predicted class,
using a single CPU thread, 10 warm-up predictions, and 228 timed predictions
per model. This timing excludes MediaPipe, image decoding, transforms, and API
overhead.

## Error analysis

Random Forest's only held-out error was thumbs up predicted as point. CNN's
most frequent confusion was peace predicted as thumbs down (5 images).
Baseline MobileNet most often confused thumbs up with fist (7 images). Tuned
MobileNet most often confused peace with open palm (6 images).

## Independent webcam evaluation

The webcam set contains 24 independently captured still frames from one
participant. Each of the six gestures was captured twice under normal light and
twice under dim light. All models scored the same frames. Accuracy includes
hand-detection failures, and the top-label comparison used no confidence threshold.

| Model | Correct | Normal light | Dim light | Macro F1 | No hand |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 18/24 | 9/12 | 9/12 | 73.23% | 3 |
| CNN | 3/24 | 2/12 | 1/12 | 4.55% | Always returns a gesture label |
| MobileNet baseline | 8/24 | 4/12 | 4/12 | 16.73% | Always returns a gesture label |

Random Forest led both evaluations, but its accuracy fell from 98.68% on
retained HaGRID images to 75.00% on the webcam frames. The webcam results
describe this participant and capture setup. The protocol scores individual
frames, so live gesture stability is outside its scope.

## Artifacts

- [Held-out metrics and latency](../../artifacts/metrics/issue-8/summary.json)
- [Webcam metrics](../../artifacts/metrics/issue-8/webcam.json)
- [Six evaluation figures](../../artifacts/figures/issue-8/)

## Reproduce the evaluation

Run from the repository root. The recorded evaluation used these local inputs:

| Input | Location |
| --- | --- |
| Accepted-image manifest and landmarks | `datasets/processed/manifest.csv` and `datasets/processed/landmarks.csv` |
| HaGRID image root | `datasets/raw/hagrid-export_100_images/` |
| Random Forest checkpoint | `.cache/issue-5/random_forest.joblib` |
| CNN and baseline MobileNet checkpoint and training history | `.cache/issue-8/{cnn,mobilenet_v3_small}/{checkpoint.pt,history.json}` |
| Independent webcam frames | `.cache/issue-8/webcam/<condition>/<gesture>/{01,02}.jpg` |

The Random Forest checkpoint must match the landmark dataset digest. Each image
checkpoint and training history must match the accepted-image manifest. The
recorded split has 318 training, 85 validation, and 76 test images. See the
[landmark baseline](landmark-baseline.md) and [image classifiers](image-classifiers.md)
for training setup. Webcam source frames are local inputs.

Use a Python 3.11 backend environment for Random Forest and MediaPipe, and a
Python 3.11 image environment for PyTorch. The commands use the environment
paths from the recorded run. Pass `--forest-python` to the runtime module if the
backend interpreter is elsewhere.

```bash
forest_python=./.venv-py311/bin/python
image_python=./.cache/issue-6/venv/bin/python

"$forest_python" -m ml.evaluation.evaluate \
  --data datasets/processed/landmarks.csv \
  --model .cache/issue-5/random_forest.joblib \
  --output .cache/issue-8/random-forest/metrics \
  --figures .cache/issue-8/random-forest/figures \
  --export-predictions

for model in cnn mobilenet_v3_small; do
  "$image_python" -m ml.evaluation.evaluate_image_classifier \
    --run ".cache/issue-8/$model" \
    --manifest datasets/processed/manifest.csv \
    --images datasets/raw/hagrid-export_100_images \
    --export-predictions || break
done

"$image_python" -m ml.evaluation.issue_8_runtime latency
"$image_python" -m ml.evaluation.issue_8_report
"$image_python" -m ml.evaluation.issue_8_runtime webcam
```

A fresh benchmark produces new timing measurements. Use `--output` on the runtime
commands and `--figures` and `--metrics` on the report generator to verify a rerun
in a temporary directory.
