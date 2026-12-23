"""Three-page Streamlit dashboard for Smart Waste Classification."""

from __future__ import annotations

import json
from collections import deque

import pandas as pd
import streamlit as st
from PIL import Image

from inference import Classifier
from utils import CLASS_NAMES, MODEL_PATH, PROJECT_ROOT, inference_settings


@st.cache_resource(max_entries=1, on_release=Classifier.close)
def load_model(modified_ns: int) -> Classifier:
    """Start one background classifier per saved model version."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python train.py` first."
        )
    return Classifier()


def predict_still(model: Classifier, data: bytes) -> None:
    try:
        with st.spinner("Classifying image…"):
            result = model.predict(data)
        show_result(result)
    except Exception as exc:
        st.error(f"Could not classify the image. {exc}")


def show_result(result: dict, *, live: bool = False) -> None:
    if result["uncertain"]:
        st.warning("Unclear image. Center one item in good light and try again.")
        return
    if live:
        st.subheader(f"{result['label'].title()} · {result['confidence']:.1%}")
    else:
        left, right = st.columns(2)
        left.metric("Predicted category", result["label"].title())
        right.metric("Confidence", f"{result['confidence']:.1%}")
    st.info(f"**Suggested bin** · {result['bin']}  \n{result['recommendation']}")
    st.caption("Three most likely categories")
    for name, score in sorted(result["probabilities"].items(), key=lambda pair: -pair[1])[:3]:
        st.progress(float(score), text=f"{name.title()} · {score:.1%}")


def prediction_page(model) -> None:
    st.title("♻️ Smart Waste Classification")
    threshold = inference_settings()["threshold"]
    st.caption(f"Center one waste item. Bin suggestions require a score of at least {threshold:.0%}. "
               "Unrelated objects can still receive high scores.")
    upload_tab, capture_tab, live_tab = st.tabs(
        ["Upload image", "Capture image", "Live webcam"],
        key="prediction_mode",
        on_change="rerun",
    )
    with upload_tab:
        uploaded = st.file_uploader(
            "Choose a JPG, JPEG, or PNG image",
            type=["jpg", "jpeg", "png"],
            key="uploaded_image",
        )
        if uploaded:
            try:
                with Image.open(uploaded) as image:
                    image.verify()
            except (OSError, ValueError):
                st.error("Unable to read a valid image.")
            else:
                st.image(uploaded.getvalue(), caption="Image preview", width="stretch",
                         alt="Uploaded waste item for classification")
                if st.button("Predict uploaded image", key="predict_upload", type="primary"):
                    predict_still(model, uploaded.getvalue())
    with capture_tab:
        captured = st.camera_input("Take a picture of a waste item") if capture_tab.open else None
        if captured and st.button("Predict captured image", key="predict_capture", type="primary"):
            predict_still(model, captured.getvalue())
    if live_tab.open:
        with live_tab:
            live_webcam_page(model, deque(maxlen=3))


@st.fragment
def live_webcam_page(model, history) -> None:
    from webcam import camera_prediction

    st.caption("Keep one item inside the green square. Only this area is sent for classification.")
    preview, details = st.columns([3, 2])
    with preview:
        result, error, warming = camera_prediction(model, history)
    with details:
        if error:
            st.error(error)
        elif warming:
            st.info("Camera on. The classifier is loading. Predictions will appear here automatically.")
        elif result:
            show_result(result, live=True)
        else:
            st.info("Choose **Start camera** and allow camera access. "
                    "The first prediction can take a moment while the classifier loads.")
            st.caption("If the picture is black, choose the HD camera from the device list.")


def dataset_page() -> None:
    st.title("Dataset")
    stats_path = PROJECT_ROOT / "results" / "dataset_statistics.json"
    splits_path = PROJECT_ROOT / "results" / "dataset_splits.json"
    if not stats_path.is_file() or not splits_path.is_file():
        st.warning("Dataset statistics are not available yet. Run `python download_dataset.py`.")
        return
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    st.write(f"**Dataset:** {stats['dataset_name']}  \n**Source:** {stats['source_repository']}")
    st.metric("Verified images", stats["total_images"])
    counts = pd.Series(stats["class_counts"], name="Images")
    st.subheader("Images per category")
    st.bar_chart(counts, color="#32734d", alt="Verified images in each waste category")
    st.subheader("Dataset split")
    split_counts = pd.Series(splits["counts"], name="Images")
    st.bar_chart(split_counts, color="#6a9676", alt="Image counts by dataset split")
    st.dataframe(
        pd.DataFrame(
            {
                "Images": [stats["class_counts"][name] for name in CLASS_NAMES],
                "Training": [
                    sum(item["label"] == name for item in splits["splits"]["train"])
                    for name in CLASS_NAMES
                ],
                "Validation": [
                    sum(item["label"] == name for item in splits["splits"]["validation"])
                    for name in CLASS_NAMES
                ],
                "Testing": [
                    sum(item["label"] == name for item in splits["splits"]["test"])
                    for name in CLASS_NAMES
                ],
            },
            index=pd.Index([name.title() for name in CLASS_NAMES]),
        ),
        width="stretch",
        alt="Training, validation and test image counts by category",
    )
    st.caption(
        f"Skipped corrupt images: {stats['corrupt_images_skipped']} · "
        f"Skipped exact duplicates: {stats['exact_duplicates_skipped']} · "
        f"Split seed: {splits['seed']}"
    )
    st.markdown(
        "Images are decoded as RGB and resized to 224 × 224. Exact duplicate files are "
        "removed before the stratified 70/15/15 split. Rotation, shifts, zoom and horizontal "
        "flips are applied by the model only during training."
    )
    st.subheader("One actual sample from each category")
    columns = st.columns(3)
    for index, name in enumerate(CLASS_NAMES):
        samples = sorted((PROJECT_ROOT / "dataset" / name).glob("*"))
        if samples:
            with columns[index % 3]:
                st.image(str(samples[0]), caption=name.title(), width="stretch",
                         alt=f"Example of {name} from the dataset")


def performance_page() -> None:
    st.title("Performance")
    metrics_path = PROJECT_ROOT / "results" / "evaluation_metrics.json"
    history_path = PROJECT_ROOT / "results" / "training_history.json"
    if not metrics_path.is_file():
        st.warning("Evaluation results are not available. Run `python evaluate.py` after training.")
        return
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    accuracy_col, loss_col, count_col = st.columns(3)
    accuracy_col.metric("Test accuracy", f"{metrics['test_accuracy']:.1%}")
    loss_col.metric("Test loss", f"{metrics['test_loss']:.4f}")
    count_col.metric("Test images", metrics["test_images"])
    settings = inference_settings()
    if settings.get("test", {}).get("accepted"):
        test = settings["test"]
        st.caption(f"At the {settings['threshold']:.0%} cutoff, the score rule accepts "
                   f"{test['accepted']} of {test['total']} test images. "
                   f"Accuracy on those images is {test['accepted_accuracy']:.1%}.")
    comparison_path = PROJECT_ROOT / "results" / "comparison.json"
    if settings.get("model") == "waste_ensemble" and comparison_path.exists():
        scores = json.loads(comparison_path.read_text())["scores"]
        st.subheader("Model selection on validation images")
        for name, value in scores.items():
            st.progress(float(value), text=f"{name} · {value:.2%}")
        st.caption("The ensemble averages both models’ class probabilities. "
                   "The learning curves below show the EfficientNetB0 classifier head.")
    report = metrics["classification_report"]
    st.subheader("Per-category scores")
    st.dataframe(
        pd.DataFrame(
            {
                "Precision": [report[name]["precision"] for name in CLASS_NAMES],
                "Recall": [report[name]["recall"] for name in CLASS_NAMES],
                "F1-score": [report[name]["f1-score"] for name in CLASS_NAMES],
                "Support": [report[name]["support"] for name in CLASS_NAMES],
            },
            index=pd.Index([name.title() for name in CLASS_NAMES]),
        ),
        width="stretch",
        alt="Test scores and sample size for each waste category",
    )
    for title, filename in (
        ("Confusion matrix", "confusion_matrix.png"),
        ("Training and validation accuracy", "accuracy_curve.png"),
        ("Training and validation loss", "loss_curve.png"),
    ):
        image_path = PROJECT_ROOT / "results" / filename
        if image_path.is_file():
            st.subheader(title)
            st.image(str(image_path), width="stretch", alt=f"{title} for the waste classifier")
    examples_path = PROJECT_ROOT / "results" / "prediction_examples.json"
    if examples_path.is_file():
        examples = json.loads(examples_path.read_text(encoding="utf-8"))
        for title, kind in (("Correct held-out predictions", "correct"), ("Incorrect held-out predictions", "incorrect")):
            st.subheader(title)
            columns = st.columns(3)
            for index, item in enumerate(examples[kind]):
                path = PROJECT_ROOT / item["path"]
                if path.is_file():
                    with columns[index % 3]:
                        st.image(
                            str(path),
                            alt=f"Test item labeled {item['actual']} and classified as {item['predicted']}",
                            caption=(
                                f"Actual: {item['actual'].title()} · "
                                f"Predicted: {item['predicted'].title()} · "
                                f"{item['confidence']:.0%}"
                            ),
                            width="stretch",
                        )
    if not history_path.is_file():
        st.info("Training history has not been generated yet.")


def main() -> None:
    st.set_page_config(page_title="Smart Waste Classifier", page_icon="♻️", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: #f5f6ef; color: #26332c; }
        [data-testid="stSidebar"] { background: #173d2b; }
        [data-testid="stSidebar"] * { color: #f5f6ef; }
        h1, h2, h3 { color: #173d2b; }
        div[data-testid="stMetric"] { background: white; padding: 1rem; border-radius: .7rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio("Pages", ["Predict", "Dataset", "Performance"])
    ensemble = inference_settings().get("model") == "waste_ensemble"
    st.sidebar.caption("Six categories · " + ("MobileNetV2 + EfficientNetB0" if ensemble else "MobileNetV2"))
    if page == "Predict":
        try:
            model = load_model(MODEL_PATH.stat().st_mtime_ns if MODEL_PATH.exists() else 0)
            if model.warmup.done():
                model.warmup.result()
        except (OSError, ImportError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
            st.info("Start with `python download_dataset.py`, then `python train.py`.")
            return
        prediction_page(model)
    elif page == "Dataset":
        dataset_page()
    else:
        performance_page()


if __name__ == "__main__":
    main()
