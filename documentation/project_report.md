# Smart Waste Classification — Project Report

## Objective

Build an accessible image-classification application that predicts one of six common waste categories and suggests a corresponding disposal stream.

## Dataset and methodology

By default, the project downloads the public TrashNet repository and uses its resized six-category image dataset. An optional `--include-realwaste` download adds matching categories from UCI RealWaste, a 4,752-image CC BY 4.0 dataset of landfill waste; Miscellaneous Trash maps to the project's `trash` class, while unsupported categories are excluded. The preparation script verifies images, skips unreadable files, deduplicates exact files by SHA-256, records observed counts, and keeps the original images in class folders. Images are resized to 224 × 224 when read. A stratified split uses 70% training, 15% validation, and 15% test data with random seed 42; the persisted split manifest allows leakage checks and repeatable evaluation. Training-only augmentation includes rotation, translations, zoom, horizontal flips, and contrast.

## Model architecture

Both networks receive 224 × 224 RGB images. The original MobileNetV2 used ten epochs of head training and ten epochs of fine-tuning with frozen Batch Normalization. The second network used a frozen ImageNet EfficientNetB0 with global average pooling, dropout of 0.3 and a six-class softmax head trained on cached features. Both classifiers used class weighting.

## Model selection

We used the same 4,277 training, 917 validation and 917 test files. All 6,111 SHA-256 hashes were unique. Similar photos can still occur across splits. The split is stratified by category. Validation accuracy was 83.42% for MobileNetV2, 85.61% for EfficientNetB0 and 86.37% for their equal-weight probability average. We selected that ensemble. The learning curves show the EfficientNetB0 head. The average has no additional trainable weights.

## Results

The ensemble classified 778 of 917 test images correctly (84.84%). The original MobileNetV2 scored 79.06% on this split. With a 50% score cutoff, 835 predictions qualified for advice and 741 were correct (88.74%). Test log loss was 0.4456.

| Category | Precision | Recall | F1-score | Test images |
|---|---:|---:|---:|---:|
| Cardboard | 0.8770 | 0.8231 | 0.8492 | 130 |
| Glass | 0.8403 | 0.8768 | 0.8582 | 138 |
| Metal | 0.8533 | 0.8722 | 0.8626 | 180 |
| Paper | 0.8938 | 0.8720 | 0.8827 | 164 |
| Plastic | 0.8381 | 0.8381 | 0.8381 | 210 |
| Trash | 0.7629 | 0.7789 | 0.7708 | 95 |

## When to give advice

The lowest cutoff tested was 50%. It reached 90.41% accuracy on 845 of 917 validation images, meeting the target of 90% accuracy at half coverage or better. The cutoff was fixed before evaluating the ensemble on the test split. The app also suppresses nearly uniform images. The webcam uses a center crop and temporal smoothing and needs separate field testing.

## Limitations

The test split was previously used to examine baseline errors. For an independent field assessment, photograph new items in realistic settings and keep photos of each object together. High scores can occur on unfamiliar objects. Follow local recycling rules.
