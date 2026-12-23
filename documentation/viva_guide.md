# Viva Preparation Guide

## Explain the project

This is a six-class image classifier. It takes one image, resizes it to 224 × 224, and predicts cardboard, glass, metal, paper, plastic, or trash. The Streamlit app shows class probabilities, confidence, a general bin suggestion, and a low-confidence warning.

## Why two networks?

The ensemble classified 778 of 917 test images correctly (84.84%). The original MobileNetV2 scored 79.06% on this split. With a 50% score cutoff, 835 predictions qualified for advice and 741 were correct (88.74%). The ensemble averages the six scores from each network. We chose it on validation accuracy. Running both networks costs more time per frame.

## Why MobileNetV2?

MobileNetV2 is a compact convolutional neural network pretrained on ImageNet. Transfer learning reuses its learned visual features. The base is initially frozen and later fine-tuned, and a small pooling/dropout/softmax head learns the six shared waste categories, so far less computation is needed than training a CNN from scratch.

## Important functions and files

- `download_dataset.py`: fetches and verifies the real source images; hashes files to remove exact duplicates; records actual counts.
- `utils.py::decode_image`: validates input and produces a 224 × 224 RGB array.
- `utils.py::predict_image`: uses the saved model, returns probabilities and bin advice.
- `utils.py::split_records`: makes deterministic stratified partitions and rejects path overlap.
- `train.py::create_model`: defines the frozen MobileNetV2 and classification head.
- `train.py::make_dataset`: decodes/resizes samples and batches without augmenting validation/test data.
- `evaluate.py::evaluate`: selects a cutoff on validation and evaluates on held-out test images and creates metrics/plots.
- `app.py`: presents the three pages and three prediction input modes.

## Common questions

**Why split before augmentation?** Augmentation is applied during training only. Validation and test images remain original, and no image path can appear in more than one partition.

**What does softmax provide?** A normalized probability distribution across the six categories; the largest value is selected as the predicted class.

**What is early stopping?** It stops when validation loss does not improve for the configured patience period and restores the best observed weights.

**Is this object detection?** No. It classifies the image or a fixed center crop. The green square is a framing guide.

**What does low confidence mean?** The model's top probability is below the validation-selected cutoff (50% for the saved model); the image should be retaken or the prediction treated cautiously.

**Can this determine local recycling rules?** No. Bin suggestions are generic guidance and local municipal rules take priority.

For the defense, quote measured values from `results/evaluation_metrics.json` and show the actual generated charts rather than estimating results.
