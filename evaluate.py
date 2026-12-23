"""Evaluate the saved classifier on the untouched held-out test split."""

from __future__ import annotations

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss

from train import RESULTS_DIR
from utils import CLASS_NAMES, MODEL_PATH, load_class_indices


from calibrate import choose_cutoff, score_summary


def evaluate() -> dict:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is unavailable. Install requirements.txt first.") from exc
    split_path = RESULTS_DIR / "dataset_splits.json"
    if not MODEL_PATH.is_file() or not split_path.is_file():
        raise FileNotFoundError("Train the model first: python train.py")

    partitions = json.loads(split_path.read_text(encoding="utf-8"))["splits"]
    split = partitions["test"]
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    class_indices = load_class_indices()
    if any(class_indices[name] != index for index, name in enumerate(CLASS_NAMES)):
        raise ValueError("Saved class indices do not match the model's expected output order.")
    from train import make_dataset

    validation = partitions["validation"]
    val_data = make_dataset(tf, validation, class_indices, batch_size=16, training=False)
    val_probs = model.predict(val_data, verbose=2)
    val_labels = np.array([class_indices[item["label"]] for item in validation])
    cutoff = choose_cutoff(val_probs, val_labels)
    report = {"threshold": cutoff, "mirror": False, "model": model.name,
              "validation": score_summary(val_probs, val_labels, cutoff)}
    print(report, flush=True)
    test_data = make_dataset(tf, split, class_indices, batch_size=32, training=False)
    probabilities = model.predict(test_data, verbose=1)
    y_true = np.asarray([class_indices[item["label"]] for item in split])
    report["test"] = score_summary(probabilities, y_true, cutoff)
    (RESULTS_DIR / "inference.json").write_text(json.dumps(report, indent=2))
    y_pred = probabilities.argmax(axis=1)
    metrics = {
        "test_images": len(y_true),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_loss": float(log_loss(y_true, probabilities, labels=list(range(len(CLASS_NAMES))))),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(CLASS_NAMES))),
            target_names=list(CLASS_NAMES),
            output_dict=True,
            zero_division=0,
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Greens", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted category")
    plt.ylabel("Actual category")
    plt.title("Waste classification · held-out test images")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    history_path = RESULTS_DIR / "training_history.json"
    if history_path.is_file():
        training = json.loads(history_path.read_text(encoding="utf-8"))
        history = training["history"]
        for metric, title, filename in (
            ("accuracy", "Training and validation accuracy", "accuracy_curve.png"),
            ("loss", "Training and validation loss", "loss_curve.png"),
        ):
            plt.figure(figsize=(8, 5))
            plt.plot(range(1, len(history[metric]) + 1), history[metric], label="Training")
            plt.plot(range(1, len(history[metric]) + 1), history[f"val_{metric}"], label="Validation")
            plt.xlabel("Epoch")
            plt.ylabel(metric.title())
            plt.title(training.get("component", "MobileNetV2") + " · " + title)
            plt.legend()
            plt.tight_layout()
            plt.savefig(RESULTS_DIR / filename, dpi=160)
            plt.close()

    examples = []
    for index, record in enumerate(split):
        item = {
            "path": record["path"],
            "actual": record["label"],
            "predicted": CLASS_NAMES[int(y_pred[index])],
            "confidence": float(probabilities[index, y_pred[index]]),
        }
        examples.append(item)
    correct = [item for item in examples if item["actual"] == item["predicted"]][:6]
    incorrect = [item for item in examples if item["actual"] != item["predicted"]][:6]
    (RESULTS_DIR / "prediction_examples.json").write_text(
        json.dumps({"correct": correct, "incorrect": incorrect}, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in metrics.items() if key != "classification_report"}, indent=2))
    print(f"Saved metrics and charts to {RESULTS_DIR}")
    return metrics


if __name__ == "__main__":
    evaluate()
