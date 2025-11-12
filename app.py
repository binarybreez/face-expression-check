# app.py
import os
import io
import cv2
import math
import json
import numpy as np
import onnxruntime as ort
import matplotlib.pyplot as plt
from huggingface_hub import snapshot_download
import gradio as gr

# FER+ labels (8 classes)
FERPLUS_LABELS = [
    "neutral", "happiness", "surprise", "sadness",
    "anger", "disgust", "fear", "contempt"
]

def softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)

def load_model():
    # Download model repo locally (cached) and pick the ONNX file
    repo_dir = snapshot_download(repo_id="onnxmodelzoo/emotion-ferplus-8")
    onnx_path = None
    for root, _, files in os.walk(repo_dir):
        for f in files:
            if f.endswith(".onnx"):
                onnx_path = os.path.join(root, f)
                break
        if onnx_path:
            break
    if onnx_path is None:
        raise FileNotFoundError("Could not find .onnx model in the repo snapshot.")

    # Create inference session (CPU provider)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    return sess, input_name

# Lazy global model
ORT_SESS = None
ORT_INPUT = None

def get_session():
    global ORT_SESS, ORT_INPUT
    if ORT_SESS is None or ORT_INPUT is None:
        ORT_SESS, ORT_INPUT = load_model()
    return ORT_SESS, ORT_INPUT

def detect_and_crop_face(bgr: np.ndarray) -> np.ndarray:
    # Use OpenCV Haar cascade; fall back to center crop if not found
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    if len(faces) > 0:
        # Choose largest face box
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        # Add a small margin
        m = int(0.1 * max(w, h))
        x0 = max(x - m, 0)
        y0 = max(y - m, 0)
        x1 = min(x + w + m, bgr.shape[1])
        y1 = min(y + h + m, bgr.shape[0])
        crop = bgr[y0:y1, x0:x1]
    else:
        # Center square crop
        h, w = bgr.shape[:2]
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        crop = bgr[y0:y0 + side, x0:x0 + side]

    return crop

def preprocess_for_ferplus(bgr: np.ndarray) -> np.ndarray:
    # Convert to grayscale 64x64, normalize to [0,1], shape [1,1,64,64]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    x = gray.astype(np.float32) / 255.0
    x = x[None, None, :, :]  # NCHW
    return x

def run_inference(image: np.ndarray, k: int = 3, blur: bool = False):
    # image is RGB from Gradio -> convert to BGR for OpenCV ops
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Optional light blur to test robustness
    if blur:
        bgr = cv2.GaussianBlur(bgr, (3, 3), sigmaX=0.8)

    # Face crop
    crop = detect_and_crop_face(bgr)

    # Preprocess for FER+
    x = preprocess_for_ferplus(crop)

    # ONNX Runtime inference
    sess, input_name = get_session()
    outputs = sess.run(None, {input_name: x})
    logits = outputs[0].squeeze().astype(np.float32)

    # Ensure probabilities
    probs = softmax(logits)
    probs = probs / probs.sum()

    # Prepare dict of all probabilities
    all_probs = {lbl: float(p) for lbl, p in zip(FERPLUS_LABELS, probs)}

    # Top-k
    order = np.argsort(-probs)
    k = max(1, min(k, len(FERPLUS_LABELS)))
    top_idx = order[:k]
    top_labels = [FERPLUS_LABELS[i] for i in top_idx]
    top_values = [float(probs[i]) for i in top_idx]

    # Build bar chart with matplotlib
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(top_labels[::-1], top_values[::-1], color="#4C78A8")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Probability")
    ax.set_title("Top‑k Expression Probabilities")
    for i, v in enumerate(top_values[::-1]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center")
    plt.tight_layout()

    return fig, all_probs

with gr.Blocks(title="Face Expression Sanity Check") as demo:
    gr.Markdown("Upload a face image, optionally apply light blur, and view top‑k expression probabilities.")
    with gr.Row():
        img = gr.Image(type="numpy", label="Face image")
        with gr.Column():
            k = gr.Slider(1, 8, value=3, step=1, label="Top‑k")
            blur = gr.Checkbox(value=False, label="Apply light blur (robustness toggle)")
            run_btn = gr.Button("Run")

    plot_out = gr.Plot(label="Top‑k probabilities")
    json_out = gr.JSON(label="All probabilities")

    run_btn.click(run_inference, inputs=[img, k, blur], outputs=[plot_out, json_out])

if __name__ == "__main__":
    demo.launch()
