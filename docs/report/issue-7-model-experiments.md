# Hyperparameter tuning and ablation studies

The scaled landmark Random Forest was selected at **96.14% validation macro F1**.
It achieved **100.00% macro F1** and **100.00% accuracy**
on the 79 held-out images.

## Protocol

All runs used the same six-class, subject-disjoint HaGRID split with 316 training,
83 validation and 79 held-out images. Seed 42 and the accepted-image manifest
were fixed across runs. Image models used 20 epochs and AdamW. Each image
checkpoint was selected by validation macro F1, with accuracy as the tiebreaker.
The same rule selected the final model before held-out evaluation.

The landmark experiment used the same accepted train and validation images and
the same MediaPipe detection for both feature vectors. It removed only division
by the maximum wrist distance. The paired forests used identical parameters,
including 300 trees, square-root feature sampling and balanced subsample weights.

Each MobileNet variant changes one setting relative to the control, except the
combined run, which tests the best individual learning rate and batch size together.

## Validation results

| Run | Configuration or change | Best epoch | Macro F1 | Accuracy |
| --- | --- | ---: | ---: | ---: |
| Landmark Random Forest | Wrist-centered, aspect-corrected, scaled landmarks | — | 96.14% | 96.39% |
| Landmarks without scaling | Wrist-centered and aspect-corrected landmarks | — | 91.04% | 91.57% |
| Custom CNN | 224 px, augmentation on | 3 | 19.24% | 25.30% |
| MobileNet control | 224 px, augmentation on, full fine-tuning, LR `3e-4`, batch 16 | 17 | 35.28% | 38.55% |
| No augmentation | Augmentation off | 13 | 33.86% | 36.14% |
| 160 px input | 160 px inputs | 20 | 33.83% | 33.73% |
| Frozen backbone | Train classifier head with frozen backbone | 13 | 30.53% | 31.33% |
| Learning rate 0.0001 | Learning rate `1e-4` | 17 | 30.13% | 31.33% |
| Learning rate 0.001 | Learning rate `1e-3` | 15 | 44.52% | 48.19% |
| Batch size 8 | Batch size 8 | 18 | 43.18% | 45.78% |
| Batch size 32 | Batch size 32 | 16 | 29.65% | 30.12% |
| Combined tuning settings | Learning rate `1e-3` and batch size 8 | 11 | 42.42% | 44.58% |

MobileNet reached **44.52%** macro F1 at learning rate `1e-3` and batch size 16.
The control scored 35.28%, and the combined run scored 42.42%.
The Random Forest's minimum leaf size of 2 tied the default on validation.
Limiting the feature fraction to 0.5 reduced macro F1 to 94.83%.
This comparison used one seed and 83 validation images, so small score differences
should be interpreted in that context.

- [Validation comparison plot](../../artifacts/figures/issue-7/validation-comparison.png)
- [Best image run training curves](../../artifacts/figures/issue-7/best-image-training.png)
- [Held-out confusion matrix](../../artifacts/figures/issue-7/final-test-confusion.png)
- [Run configurations, validation metrics and selection](../../artifacts/metrics/issue-7/comparison.json)
- [Held-out metrics by class](../../artifacts/metrics/issue-7/final-test/model_metrics.json)
- [Reproduction commands](../../ml/experiments/README.md)
