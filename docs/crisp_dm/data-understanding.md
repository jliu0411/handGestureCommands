# Data Understanding

The reference experiment uses the Gesture Detection Connoisseurs 100-image
export of HaGRIDv2. It selects 100 JPEGs per class for `palm`, `fist`, `like`,
`dislike`, `peace`, and `point`. All 600 candidate images have a subject ID,
representing 544 distinct IDs. The subset publisher's card declares CC BY-SA
4.0, and upstream HaGRIDv2 publishes a modified CC BY-SA 4.0 license.
[Dataset sources, attribution, and licensing](../../datasets/README.md#hagridv2-export)

## Exploratory findings

The macOS Apple Silicon EDA run decoded all 600 images and found 39 stored
resolutions. The most common resolution was 512 × 683 pixels (371 images,
61.8%). MediaPipe detected a hand in 530 images, and 479 passed preprocessing.
Retention ranged from 69 of 100 for `point` to 95 of 100 for `palm`. No
duplicate groups were found by the SHA-256 audit, and the recorded subject IDs
were disjoint across splits. The test split had 5 to 18 images per gesture.
[Full EDA report](../report/eda.md)

![Stacked bars showing retained images, missing hand detections, and target-hand mismatches by gesture](../../artifacts/figures/eda/preprocessing_outcomes.png)

*Figure 1. Preprocessing outcomes for 600 HaGRIDv2 candidate images in the
macOS EDA run. The pipeline retained 479 images, excluded 70 with no detected
hand, and excluded 51 where the detected hand did not match the target box.*

![Retained gesture counts across the training, validation, and test splits](../../artifacts/figures/eda/retained_class_counts_by_split.png)

*Figure 2. Class counts after filtering and splitting by subject ID in the
macOS EDA run. The train, validation, and test splits contain 318, 85, and 76
images, respectively.*

Additional figures: [Raw image resolutions](../../artifacts/figures/eda/image_resolutions.png)
and [Gesture examples by preprocessing outcome](../../artifacts/figures/eda/gesture_examples.png).

## Dataset limitations

The exporter takes the first images per category from the upstream archive.
The resulting convenience sample is small, and detector filtering favors
clearer poses and framing. Demographic coverage was not quantified for the
600-image sample, and the inspected annotations lack explicit lighting and
background fields. The small held-out class counts limit per-gesture estimates.
Still-image results apply to retained HaGRIDv2 images. Generalization to live
webcam use depends on separate testing across users, lighting, camera angles,
distance, and occlusion. [EDA limitations](../report/eda.md#metadata-and-limitations)
