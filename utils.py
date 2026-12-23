"""Shared image, model, and waste-disposal helpers."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
IMAGE_SIZE = (224, 224)
MODEL_PATH = PROJECT_ROOT / "models" / "waste_classifier.keras"
CLASS_INDEX_PATH = PROJECT_ROOT / "models" / "class_indices.json"
BIN_GUIDANCE = {
    "cardboard": ("Paper recycling", "Keep cardboard clean and dry; flatten it before recycling."),
    "glass": ("Glass recycling", "Empty and rinse glass containers; check local rules for broken glass."),
    "metal": ("Metal recycling", "Empty metal containers and place them in the appropriate recycling bin."),
    "paper": ("Paper recycling", "Recycle clean, dry paper; greasy or wet paper belongs in general waste."),
    "plastic": ("Plastic recycling", "Check the local recycling symbol rules and rinse containers first."),
    "trash": ("General waste", "Place this item in general waste unless your local program accepts it."),
}


def decode_image(image: Image.Image | np.ndarray | bytes | str | Path) -> np.ndarray:
    """Return one valid RGB image resized to the model's 224x224 input."""
    try:
        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] not in (3, 4):
                raise ValueError("Expected an RGB or RGBA image array.")
            source = Image.fromarray(image.astype(np.uint8))
        elif isinstance(image, Image.Image):
            source = image
        elif isinstance(image, bytes):
            from io import BytesIO

            source = Image.open(BytesIO(image))
        else:
            source = Image.open(image)
        import tensorflow as tf

        if source.format == "JPEG" and source.getexif().get(274, 1) == 1 and isinstance(image, (bytes, str, Path)):
            raw = image if isinstance(image, bytes) else Path(image).read_bytes()
            rgb = tf.io.decode_jpeg(raw, channels=3)
        else:
            rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
        return tf.image.resize(rgb, IMAGE_SIZE).numpy()
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise ValueError(f"Unable to read a valid image: {exc}") from exc


def load_class_indices(path: Path = CLASS_INDEX_PATH) -> dict[str, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Class mapping is missing: {path}")
    mapping = json.loads(path.read_text(encoding="utf-8"))
    if set(mapping) != set(CLASS_NAMES):
        raise ValueError("Class mapping must contain all six TrashNet categories.")
    return {name: int(mapping[name]) for name in CLASS_NAMES}


def inference_settings():
    path = PROJECT_ROOT / "results" / "inference.json"
    if path.exists() and MODEL_PATH.exists() and path.stat().st_mtime >= MODEL_PATH.stat().st_mtime:
        return json.loads(path.read_text())
    return {"threshold": .60, "mirror": False}


def overlay_text(result):
    if result["uncertain"]:
        return "Center one item"
    return f"{result['label'].title()}  {result['confidence']:.0%}"


def predict_image(
    model: Any, image: Image.Image | np.ndarray | bytes | str | Path
) -> dict[str, Any]:
    """Classify an image and return ordered probabilities and disposal advice."""
    pixels = decode_image(image)
    settings = inference_settings()
    batch = pixels[None]
    scores = model(batch, training=False) if callable(model) else model.predict(batch, verbose=0)
    probabilities = np.asarray(scores).mean(axis=0)
    if probabilities.shape != (len(CLASS_NAMES),):
        raise ValueError(f"Expected six model outputs; received {probabilities.shape}.")
    index = int(np.argmax(probabilities))
    label = CLASS_NAMES[index]
    bin_name, recommendation = BIN_GUIDANCE[label]
    return {
        "label": label,
        "uncertain": bool(probabilities.max() < settings["threshold"] or pixels.mean(axis=2).std() < 5),
        "confidence": float(probabilities[index]),
        "probabilities": {name: float(probabilities[i]) for i, name in enumerate(CLASS_NAMES)},
        "bin": bin_name,
        "recommendation": recommendation,
    }


def process_video_frame(
    model: Any, frame_rgb: np.ndarray, recent_probabilities: deque[np.ndarray]
) -> tuple[np.ndarray, dict[str, Any]]:
    """Classify, smooth, and annotate one RGB webcam frame."""
    # Only the center square is classified. Ignore the background outside the guide.
    h, w = frame_rgb.shape[:2]
    side = int(min(h, w) * .8)
    x, y = (w - side) // 2, (h - side) // 2
    crop = frame_rgb[y:y + side, x:x + side]
    result = predict_video_crop(model, crop, recent_probabilities)
    return annotate_frame(frame_rgb, result), result


def predict_video_crop(
    model: Any, crop: np.ndarray, recent_probabilities: deque[np.ndarray]
) -> dict[str, Any]:
    """Smooth the contents of the guide, whether cropped here or by the browser."""
    return smooth_video_prediction(predict_image(model, crop), crop, recent_probabilities)


def smooth_video_prediction(
    prediction: dict[str, Any], crop: np.ndarray, recent_probabilities: deque[np.ndarray]
) -> dict[str, Any]:
    """Keep the rolling average local to one live camera session."""
    if crop.mean(axis=2).std() < 5:
        recent_probabilities.clear()
        prediction["uncertain"] = True
        return prediction
    recent_probabilities.append(
        np.asarray(list(prediction["probabilities"].values()), dtype=np.float32)
    )
    probabilities = np.mean(recent_probabilities, axis=0)
    label = CLASS_NAMES[int(probabilities.argmax())]
    bin_name, recommendation = BIN_GUIDANCE[label]
    result = {
        "label": label,
        # Never keep showing the previous item's bin while the label is changing.
        "uncertain": bool(prediction["uncertain"] or label != prediction["label"]
                          or probabilities.max() < inference_settings()["threshold"]),
        "confidence": float(probabilities.max()),
        "probabilities": {
            name: float(probabilities[index]) for index, name in enumerate(CLASS_NAMES)
        },
        "bin": bin_name,
        "recommendation": recommendation,
    }
    return result


def annotate_frame(frame_rgb, result):
    import cv2

    annotated = frame_rgb.copy()
    h, w = annotated.shape[:2]
    side = int(min(h, w) * .8)
    x, y = (w - side) // 2, (h - side) // 2
    cv2.rectangle(annotated, (x, y), (x + side, y + side), (65, 215, 140), 2)
    cv2.putText(
        annotated,
        overlay_text(result),
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (20, 90, 45),
        2,
        cv2.LINE_AA,
    )
    return annotated


def split_records(records: list[dict[str, str]], seed: int = 42) -> dict[str, list[dict[str, str]]]:
    """Create reproducible stratified 70/15/15 partitions without path overlap."""
    from sklearn.model_selection import train_test_split

    labels = [record["label"] for record in records]
    train, remainder = train_test_split(
        records, test_size=0.30, random_state=seed, stratify=labels
    )
    remainder_labels = [record["label"] for record in remainder]
    validation, test = train_test_split(
        remainder, test_size=0.50, random_state=seed, stratify=remainder_labels
    )
    partitions = {"train": train, "validation": validation, "test": test}
    path_sets = [{record["path"] for record in subset} for subset in partitions.values()]
    if any(path_sets[i] & path_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Data leakage detected between dataset splits.")
    return partitions
