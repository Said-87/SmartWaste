"""Train a class-balanced, fine-tuned MobileNetV2 waste classifier."""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from utils import CLASS_NAMES, PROJECT_ROOT, split_records

DATASET_DIR = PROJECT_ROOT / "dataset"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"


def collect_records() -> list[dict[str, str]]:
    records = [
        {"path": str(path.relative_to(PROJECT_ROOT)), "label": class_name}
        for class_name in CLASS_NAMES
        for path in sorted((DATASET_DIR / class_name).glob("*"))
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    counts = {name: sum(record["label"] == name for record in records) for name in CLASS_NAMES}
    if not records or any(count < 2 for count in counts.values()):
        raise RuntimeError(
            "Dataset is incomplete. Run `python download_dataset.py` and verify all six classes."
        )
    return records


def create_model(tf):
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(0.10),
            tf.keras.layers.RandomTranslation(0.10, 0.10),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomContrast(0.10),
            tf.keras.layers.RandomBrightness(0.12),
        ],
        name="training_augmentation",
    )
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3), name="image")
    x = augmentation(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1, name="mobilenetv2_preprocessing")(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs, outputs, name="smart_waste_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base


def make_dataset(tf, records, class_indices, batch_size, training):
    paths = [str(PROJECT_ROOT / record["path"].replace(chr(92), "/")) for record in records]
    labels = [class_indices[record["label"]] for record in records]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(records), seed=42, reshuffle_each_iteration=True)

    def load_image(path, label):
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, [224, 224])
        return image, label

    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    options = tf.data.Options()
    options.experimental_deterministic = True
    return dataset.with_options(options)


def compute_class_weights(
    records: list[dict[str, str]], class_indices: dict[str, int]
) -> dict[int, float]:
    counts = np.bincount(
        [class_indices[record["label"]] for record in records],
        minlength=len(class_indices),
    )
    if np.any(counts == 0):
        raise ValueError("Every class must have training examples to compute class weights.")
    return {
        index: float(len(records) / (len(counts) * count))
        for index, count in enumerate(counts)
    }


def train(epochs: int = 20, batch_size: int = 32) -> None:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is unavailable. Use Python 3.12 and run `pip install -r requirements.txt`."
        ) from exc

    records = collect_records()
    partitions = split_records(records, seed=42)
    tf.keras.utils.set_random_seed(42)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    class_indices = {name: index for index, name in enumerate(CLASS_NAMES)}
    split_metadata = {
        "seed": 42,
        "ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "counts": {name: len(items) for name, items in partitions.items()},
        "splits": partitions,
    }
    split_path = RESULTS_DIR / "dataset_splits.json"
    split_path.write_text(json.dumps(split_metadata, indent=2), encoding="utf-8")
    (MODEL_DIR / "class_indices.json").write_text(
        json.dumps(class_indices, indent=2), encoding="utf-8"
    )

    model, base = create_model(tf)
    checkpoint = MODEL_DIR / "waste_classifier.keras"
    training_data = make_dataset(
        tf, partitions["train"], class_indices, batch_size, training=True
    )
    validation_data = make_dataset(
        tf, partitions["validation"], class_indices, batch_size, training=False
    )
    class_weights = compute_class_weights(partitions["train"], class_indices)
    head_epochs = min(10, max(1, epochs // 2))

    def fit_stage(stage_epochs: int):
        return model.fit(
            training_data,
            validation_data=validation_data,
            epochs=stage_epochs,
            class_weight=class_weights,
            callbacks=[
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1
                ),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
                )
            ],
            shuffle=False,
            verbose=1,
        )

    head_history = fit_stage(head_epochs)
    best_validation_loss = float(np.min(head_history.history["val_loss"]))
    model.save(checkpoint)
    history_data = {
        key: list(values) for key, values in head_history.history.items()
    }
    epochs_completed = len(head_history.epoch)

    fine_tune_epochs = epochs - head_epochs
    if fine_tune_epochs:
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        fine_tune_history = fit_stage(fine_tune_epochs)
        fine_tune_best_loss = float(np.min(fine_tune_history.history["val_loss"]))
        for key, values in fine_tune_history.history.items():
            history_data.setdefault(key, []).extend(values)
        epochs_completed += len(fine_tune_history.epoch)
        if fine_tune_best_loss < best_validation_loss:
            best_validation_loss = fine_tune_best_loss
            model.save(checkpoint)

    history_data = {
        key: [float(value) for value in values] for key, values in history_data.items()
    }
    (RESULTS_DIR / "training_history.json").write_text(
        json.dumps(
            {
                "epochs_completed": epochs_completed,
                "best_validation_loss": best_validation_loss,
                "history": history_data,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved best model to {checkpoint}")
    print(f"Saved split metadata and training history to {RESULTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    train(epochs=args.epochs, batch_size=args.batch_size)

