"""A local browser preview with one outstanding classification per camera."""

from __future__ import annotations

import base64
import logging
from collections import deque
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from inference import Classifier
from utils import IMAGE_SIZE, overlay_text, smooth_video_prediction


_camera = st.components.v2.component(
    "smart_waste_live_preview",
    html="""
    <div class="controls" role="group" aria-label="Live camera controls">
      <button type="button">Start camera</button>
      <select aria-label="Camera"><option value="">Default camera</option></select>
    </div>
    <div class="preview" hidden>
      <video muted autoplay playsinline aria-label="Live preview of the waste item"></video>
      <div class="guide"></div>
      <span></span>
    </div>
    <div role="alert"></div>
    """,
    css="""
    .controls { display:flex; gap:.6rem; flex-wrap:wrap; }
    button, select { font:inherit; border-radius:var(--st-button-radius); padding:.55rem .8rem; }
    button { background:var(--st-primary-color); color:white; border:0; cursor:pointer; }
    select { min-width:0; flex:1 1 10rem; color:var(--st-text-color);
             border:1px solid var(--st-widget-border-color); background:var(--st-background-color); }
    .preview { position:relative; margin-top:.8rem; overflow:hidden;
               border-radius:var(--st-base-radius); background:#10241c; }
    video { display:block; width:100%; aspect-ratio:4/3; object-fit:cover; }
    .guide { position:absolute; inset:10% 20%; border:3px solid #62eea3;
             box-shadow:0 0 0 100vmax #001b163d, inset 0 0 0 1px #10241c; }
    span { position:absolute; top:2%; left:2%; padding:.25rem .65rem; border-radius:.4rem;
           color:white; background:#10241c; font-weight:600; }
    [role=alert]:not(:empty) { margin-top:.75rem; color:var(--st-red-text-color); }
    """,
    js=Path(__file__).with_name("webcam.js").read_text(encoding="utf-8"),
)


def decode_sample(encoded: str) -> np.ndarray:
    """Accept only the small JPEG produced by the camera canvas."""
    if not isinstance(encoded, str) or len(encoded) > 200_000:
        raise ValueError("Invalid webcam sample")
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True)), formats=["JPEG"]) as image:
        if image.size != IMAGE_SIZE:
            raise ValueError("Unexpected webcam image dimensions")
        return np.asarray(image.convert("RGB"))


def camera_prediction(model: Classifier, history: deque) -> tuple[dict | None, str | None, bool]:
    """Acknowledge the sample only after processing, so slow CPUs never queue frames."""
    sample = st.session_state.get("live_camera", {}).get("sample")
    result = error = None
    reply: dict = {"size": IMAGE_SIZE[0]}
    if sample:
        if sample.get("reset"):
            history.clear()
        if "jpeg" in sample and not model.warmup.done():
            reply.update(id=sample["id"], label="Preparing classifier…", warming=True)
        elif "jpeg" in sample:
            reply["id"] = sample["id"]
            try:
                crop = decode_sample(sample["jpeg"])
                result = smooth_video_prediction(model.predict(crop), crop, history)
                reply["label"] = overlay_text(result)
            except Exception:
                logging.exception("Live camera prediction failed")
                history.clear()
                error = "Could not classify this frame. Stop and restart the camera if this continues."
                reply["label"] = "Retrying…"
    _camera(key="live_camera", data=reply, on_sample_change=lambda: None)
    return result, error, bool(reply.get("warming"))
