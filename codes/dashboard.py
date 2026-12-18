# Single-image prediction demo with top-3 classes and Grad-CAM.
# Run: streamlit run codes/dashboard.py
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch

CODES_DIR = Path(__file__).resolve().parent
if str(CODES_DIR) not in sys.path:
    sys.path.insert(0, str(CODES_DIR))

from eval_and_export import default_layer, gradcam, overlay
from train import CLASS_NAMES, GAMMA, GRAY_MEAN, GRAY_STD, RAW_DIR, RUNS_DIR, SPLITS_DIR, load_trained, parse_size

MODELS = [
    ("EfficientNet-B0", "efficientnet_b0", "efficientnet_b0", {"binary": "1e-3", "multi": "1e-3"}),
    ("Xception", "legacy_xception", "timm:legacy_xception", {"binary": "3e-4", "multi": "3e-4"}),
    ("DenseNet-121", "densenet121", "densenet121", {"binary": "3e-4", "multi": "3e-4"}),
]
TASKS = [("12-class", "multi"), ("binary", "binary")]


@st.cache_resource
def get_model(run_name):
    model, config = load_trained(run_name)
    return model, config, default_layer(model, config)


@st.cache_data
def load_test_split():
    return pd.read_csv(SPLITS_DIR / "group_test.csv")


def preprocess_bytes(raw_bytes, size="96x160", preprocess="none"):
    w, h = parse_size(size)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    raw = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raw = np.asarray(Image.open(io.BytesIO(raw_bytes)).convert("L"), dtype=np.uint8)
    resized = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR)
    gray = resized.astype(np.float32) / 255.0
    if preprocess == "gamma":
        proc = gray ** GAMMA
    elif preprocess == "clahe":
        proc = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(resized).astype(np.float32) / 255.0
    else:
        proc = gray
    tensor = ((torch.from_numpy(proc) - GRAY_MEAN) / GRAY_STD)[None, None]
    return gray, raw.shape, tensor


st.set_page_config(page_title="Solar Panel Thermal Anomaly Demo", layout="centered")
st.title("Solar Panel Thermal Anomaly Prediction")

with st.sidebar:
    model_idx = st.selectbox("Model", range(len(MODELS)), format_func=lambda i: MODELS[i][0])
    task_label, task_slug = st.radio("Task", TASKS, format_func=lambda x: x[0], horizontal=True)
    input_mode = st.radio("Input", ["Test set image", "Upload image"], horizontal=True)

    _, slug, train_model, lrs = MODELS[model_idx]
    run_name = f"bench_{slug}_{task_slug}_s42"

    selected_file, true_label, uploaded = None, None, None
    if input_mode == "Test set image":
        split_path = SPLITS_DIR / "group_test.csv"
        if not split_path.exists():
            st.error("Split file missing. Run:\n\n`python codes/prepare_data.py`")
        else:
            test_df = load_test_split()
            cls = st.selectbox("Class", CLASS_NAMES)
            cls_files = sorted(
                test_df.loc[test_df["label"] == cls, "file"],
                key=lambda f: (int(Path(f).stem) if Path(f).stem.isdigit() else 0, Path(f).name),
            )
            selected_file = st.selectbox("Image", cls_files, format_func=lambda f: Path(f).name)
            true_label = cls if task_slug == "multi" else ("No-Anomaly" if cls == "No-Anomaly" else "Anomaly")
    else:
        uploaded = st.file_uploader("Upload grayscale IR image", type=["jpg", "jpeg", "png", "bmp", "webp"])

if not (RUNS_DIR / run_name / "checkpoints" / "best.pt").exists():
    st.error(
        f"Missing trained run `runs/{run_name}`.\n\n"
        f"Create it with:\n```powershell\n"
        f"python codes/train.py --model {train_model} --task {task_slug} --lr {lrs[task_slug]} "
        f"--seed 42 --pretrained --two_stage --eval_test --run_name {run_name}\n```"
    )
    st.stop()

raw_bytes, caption_name = None, ""
if input_mode == "Test set image":
    if not (RAW_DIR / "images").exists():
        st.error(
            "Dataset folder `data/raw/InfraredSolarModules` is missing.\n\n"
            "Download it with:\n```powershell\n"
            "New-Item -ItemType Directory -Force data\\raw\\download\n"
            "Invoke-WebRequest https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip -OutFile data\\raw\\download\\2020-02-14_InfraredSolarModules.zip\n"
            "Expand-Archive data\\raw\\download\\2020-02-14_InfraredSolarModules.zip -DestinationPath data\\raw\n```"
        )
        st.stop()
    if selected_file:
        raw_bytes = (RAW_DIR / selected_file).read_bytes()
        caption_name = Path(selected_file).name
else:
    if uploaded is None:
        st.info("Upload a thermal module image in the sidebar or switch Input to Test set image.")
        st.stop()
    raw_bytes = uploaded.getvalue()
    caption_name = uploaded.name

model, config, layer = get_model(run_name)
try:
    gray, (orig_h, orig_w), tensor = preprocess_bytes(raw_bytes, config["size"], config["preprocess"])
except Exception:
    st.error(f"Could not read '{caption_name}' as an image.")
    st.stop()

heat, probs, pred = gradcam(model, layer, tensor)
class_names = config["class_names"]
top = probs.argsort()[::-1][:3]

if true_label is not None:
    st.caption(f"Image: {caption_name} (original {orig_w}x{orig_h}) | True class: {true_label}")
else:
    st.caption(f"Image: {caption_name} (original {orig_w}x{orig_h})")

col1, col2 = st.columns(2)
col1.image(gray, caption=f"Input ({config['size']})", width=220, clamp=True)
col2.image(np.clip(overlay(gray, heat), 0.0, 1.0), caption=f"Grad-CAM: {class_names[pred]}", width=220, clamp=True)

st.subheader("Top-3 Predicted Classes")
rows = [{"Rank": rank, "Class": class_names[k], "Probability": f"{probs[k]:.3f}"} for rank, k in enumerate(top, 1)]
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
