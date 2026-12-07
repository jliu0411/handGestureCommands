# Data Preparation

1. Verify the export ZIP against its SHA-256 checksum and join the selected
   images to the full and reduced annotations by image ID. Validate the class
   label and target bounding box, keeping one target hand per image.
2. Decode each image and screen for exact SHA-256 matches and near-duplicates
   using a 128-bit perceptual difference hash with a Hamming distance of six
   or less. Run MediaPipe Hands on the full frame, downscaling its longest
   edge to 960 pixels when needed. Keep detections with at least 11 of 21
   landmarks inside the target box after expanding it by 15% on each side.
3. Encode 21 hand landmarks as 63 coordinates for the Random Forest. Center
   them on the wrist, correct the vertical axis for image aspect ratio, and
   divide by the maximum landmark distance from the wrist. Webcam classifier
   inference uses the same normalization. The CNN and MobileNet experiments
   use the accepted full images and the same splits from the macOS run. They
   preserve aspect ratio, pad to 224 × 224, and apply ImageNet normalization.
   Horizontal flips and brightness and contrast jitter are training-only.
4. Assign the retained images to six shuffled stratified group folds using
   seed 42 and subject ID as the group. Use the first fold for test, the
   second for validation, and the remaining four for training. Validation
   guides model selection, while the test fold provides held-out evaluation.
   Preparation writes accepted feature rows to `landmarks.csv`, per-image
   outcomes to `manifest.csv`, and run counts and settings to `metadata.json`.

Implementation: [Preparation](../../ml/preprocessing/prepare.py),
[HaGRID import and split](../../ml/preprocessing/hagrid_subset.py),
[Landmark features](../../ml/preprocessing/features.py), and
[Image classifier transforms](../../ml/data/image_transforms.py).

| Run | Candidates | No hand detected | Target-hand mismatch | Retained | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference Random Forest | 600 | 71 | 51 | 478 | 316 | 83 | 79 |
| macOS Apple Silicon EDA and image-classifier dataset | 600 | 70 | 51 | 479 | 318 | 85 | 76 |

Reproduction details: [Reference dataset guide](../../datasets/README.md),
[macOS EDA](../report/eda.md#figures-and-reproduction), and
[Image classifier experiments](../report/image-classifiers.md).
