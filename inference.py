"""Keep TensorFlow's compiled kernels alive across Streamlit reruns."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import numpy as np

from utils import CLASS_NAMES, IMAGE_SIZE, MODEL_PATH, load_class_indices, predict_image


@lru_cache(maxsize=1)
def _model():
    import tensorflow as tf
    import keras

    mapping = load_class_indices()
    if any(mapping[name] != index for index, name in enumerate(CLASS_NAMES)):
        raise ValueError("Saved class indices do not match the model's expected output order.")
    model = keras.models.load_model(MODEL_PATH, compile=False)
    return tf.function(model, reduce_retracing=True)


def _warm_up():
    _model()(np.zeros((1, *IMAGE_SIZE, 3), dtype=np.float32), training=False)


def _predict(image):
    return predict_image(_model(), image)


class Classifier:
    """Share one worker across camera and still images. History stays in each session."""

    def __init__(self):
        self.pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
        self.warmup = self.pool.submit(_warm_up)

    def predict(self, image: bytes | np.ndarray) -> dict:
        # Streamlit can reload the module while keeping the cached pool alive.
        # The pickler must see the callable from the current module.
        from inference import _predict as predict_frame

        self.warmup.result()
        return self.pool.submit(predict_frame, image).result()

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
