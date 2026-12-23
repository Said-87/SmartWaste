"""Select by validation accuracy. Keep originals and output a separate deployable model."""
import json
import numpy as np
from train import RESULTS_DIR, make_dataset
from utils import MODEL_PATH, PROJECT_ROOT, load_class_indices


def main():
    import tensorflow as tf
    dest = PROJECT_ROOT / "experiments" / "efficientnetb0"
    mobile = tf.keras.models.load_model(MODEL_PATH, compile=False)
    if mobile.name == "waste_ensemble":
        mobile = mobile.get_layer("smart_waste_classifier")
    efficient = tf.keras.models.load_model(dest / "candidate.keras", compile=False)
    classes = load_class_indices()
    rows = json.loads((RESULTS_DIR / "dataset_splits.json").read_text())["splits"]["validation"]
    ds = make_dataset(tf, rows, classes, 16, False)
    labels = np.array([classes[r["label"]] for r in rows])
    a, b = [model.predict(ds, verbose=2) for model in (mobile, efficient)]
    options = {"MobileNetV2": a, "EfficientNetB0": b, "Ensemble": (a + b) / 2}
    scores = {name: float((probs.argmax(1) == labels).mean()) for name, probs in options.items()}
    winner = max(scores, key=scores.get)
    print(scores, winner, flush=True)
    if winner == "Ensemble":
        image = tf.keras.Input((224, 224, 3))
        out = tf.keras.layers.Average()([mobile(image, training=False), efficient(image, training=False)])
        selected = tf.keras.Model(image, out, name="waste_ensemble")
    else:
        selected = mobile if winner == "MobileNetV2" else efficient
    selected.save(dest / "selected.keras")
    (dest / "comparison.json").write_text(json.dumps(dict(scores=scores, winner=winner), indent=2))


if __name__ == "__main__":
    main()
