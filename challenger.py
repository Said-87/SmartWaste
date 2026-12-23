"""Train a fast EfficientNetB0 challenger on cached features from the same split."""
import json

import numpy as np
from train import RESULTS_DIR, make_dataset, compute_class_weights
from utils import PROJECT_ROOT, load_class_indices


def main():
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    dest = PROJECT_ROOT / "experiments" / "efficientnetb0"
    dest.mkdir(parents=True, exist_ok=True)
    classes = load_class_indices()
    parts = json.loads((RESULTS_DIR / "dataset_splits.json").read_text())["splits"]
    base = tf.keras.applications.EfficientNetB0(include_top=False, pooling="avg",
                                               input_shape=(224, 224, 3), weights="imagenet")
    base.trainable = False

    def features(part):
        records = parts[part]
        ds = make_dataset(tf, records, classes, 16, False)
        x = base.predict(ds, verbose=2)
        return x, np.array([classes[r["label"]] for r in records])

    train_x, train_y = features("train")
    val = features("validation")
    head = tf.keras.Sequential([
        tf.keras.Input(shape=(train_x.shape[1],)),
        tf.keras.layers.Dropout(.3),
        tf.keras.layers.Dense(len(classes), activation="softmax"),
    ])
    head.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = head.fit(train_x, train_y, validation_data=val, epochs=40, verbose=2,
                       class_weight=compute_class_weights(parts["train"], classes),
                       callbacks=[tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=.5),
                                  tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    model = tf.keras.Model(base.input, head(base.output))
    model.save(dest / "candidate.keras")
    scores = head.evaluate(*val, verbose=0, return_dict=True)
    (dest / "validation.json").write_text(json.dumps(dict(scores=scores, history=history.history), indent=2))
    print(scores)


if __name__ == "__main__":
    main()
