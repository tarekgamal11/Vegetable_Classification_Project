"""VegVision | CPU inference app. Run: python -m streamlit run app.py"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pandas as pd
import streamlit as st

from inference import load_metadata, open_rgb, predict_image

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(page_title="VegVision · Vegetable classifier", page_icon="🥦", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1040px; padding-top: 3rem; padding-bottom: 2rem;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_classifier(model_stamp, metadata_stamp):
    import tensorflow as tf

    metadata = load_metadata(ARTIFACTS)
    model = tf.keras.models.load_model(ARTIFACTS / "model.keras", compile=False)
    expected_shape = tuple(metadata["image_size"]) + (3,)
    if tuple(model.input_shape[1:]) != expected_shape or model.output_shape[-1] != len(metadata["class_names"]):
        raise ValueError("Model shape does not match metadata.")
    return model, metadata, tf


st.title("🥦 VegVision")
st.write("Identify a vegetable from an image using a trained convolutional neural network.")

required = [ARTIFACTS / "model.keras", ARTIFACTS / "metadata.json"]
if not all(path.is_file() for path in required):
    st.warning("The trained model is not installed yet.")
    st.markdown("**First train the notebook in Google Colab.** Run all cells, download the final export ZIP, then extract its `artifacts` folder into this project. Restart the app. No laptop training is required.")
    st.stop()

try:
    with st.spinner("Loading the trained CNN…"):
        model, metadata, tf = load_classifier(*(p.stat().st_mtime_ns for p in required))
except Exception as error:
    st.error(f"Unable to load the classifier: {error}")
    st.info("Make sure both model.keras and metadata.json are from the same Colab export and install the project requirements.")
    st.stop()

predict_tab, report_tab = st.tabs(["Identify vegetable", "Model evaluation"])

with predict_tab:
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Upload an image")
        uploaded = st.file_uploader("Choose a JPG, PNG or WebP image", type=["jpg", "jpeg", "png", "webp"])
        image = None
        if uploaded is not None:
            try:
                image = open_rgb(uploaded)
                st.image(image, caption="Uploaded image", use_container_width=True)
            except Exception as error:
                st.error(f"Could not open this image: {error}")
    with right:
        st.subheader("Prediction")
        if image is None:
            st.info("Upload a clear photo of a single vegetable to see the classification.")
        else:
            try:
                with st.spinner("Classifying…"):
                    predictions = predict_image(model, image, metadata, tf)
                name, score = predictions[0]
                st.metric("Predicted vegetable", name.replace("_", " "))
                st.metric("Model confidence", f"{score:.1%}")
                if score < 0.60:
                    st.warning("Low model confidence. Try a clearer photo with one vegetable.")
                st.write("**Top predictions**")
                for label, probability in predictions:
                    st.write(f"{label.replace('_', ' ')} · {probability:.1%}")
                    st.progress(float(max(0.0, min(1.0, probability))))
            except Exception as error:
                st.error(f"Prediction failed: {error}")
        st.caption("Confidence is the model's softmax score, not a guarantee. Images outside the trained vegetable classes can still receive high scores.")
    with st.expander(f"Supported vegetables ({len(metadata['class_names'])})"):
        st.write(", ".join(metadata["class_names"]))

with report_tab:
    st.subheader("Held-out test results")
    metrics_path = ARTIFACTS / "metrics.json"
    if not metrics_path.is_file():
        st.info("No evaluation report was exported. Run the notebook through its final evaluation cell.")
    else:
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics.get("model_sha256") != metadata["model_sha256"]:
                raise ValueError("Evaluation report belongs to another model.")
            cols = st.columns(4)
            cols[0].metric("Test accuracy", f"{metrics['test_accuracy']:.2%}")
            cols[1].metric("Macro F1", f"{metrics['macro_f1']:.2%}")
            cols[2].metric("Top-3 accuracy", f"{metrics['test_top3_accuracy']:.2%}")
            cols[3].metric("Test images", f"{metrics['test_images']:,}")
            st.caption("Computed on the dataset's separate official test folder, after selecting the checkpoint on validation loss.")
            st.write(f"**Model parameters:** {metrics['parameters']:,}  |  **Best epoch:** {metrics['best_epoch']}")
            history_path = ARTIFACTS / "history.csv"
            if history_path.is_file():
                history = pd.read_csv(history_path).set_index("epoch")
                a, b = st.columns(2)
                with a:
                    st.write("**Accuracy by epoch**")
                    st.line_chart(history[["accuracy", "val_accuracy"]])
                with b:
                    st.write("**Loss by epoch**")
                    st.line_chart(history[["loss", "val_loss"]])
            report_path = ARTIFACTS / "classification_report.csv"
            if report_path.is_file():
                st.write("**Per-class evaluation**")
                report = pd.read_csv(report_path)
                st.dataframe(report, hide_index=True, use_container_width=True)
            matrix_path = ARTIFACTS / "confusion_matrix.png"
            if matrix_path.is_file():
                st.write("**Confusion matrix**")
                st.image(str(matrix_path), use_container_width=True)
        except Exception as error:
            st.error(f"Could not read the evaluation report: {error}")
    st.divider()
    st.write("**CNN architecture**")
    st.write(metadata.get("architecture", "Convolutional neural network"))
    st.caption(f"Input: {metadata['image_size'][0]} × {metadata['image_size'][1]} RGB · {len(metadata['class_names'])} output classes")
