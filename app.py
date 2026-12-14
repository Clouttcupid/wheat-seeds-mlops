"""Wheat-Seeds Variety Classifier — Streamlit web app.

Run locally:   streamlit run app.py
Deployed on:   Streamlit Community Cloud (see README.md)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "wheat_seeds_model.keras"
INFO_PATH = ROOT / "model" / "model_info.json"
DATA_PATH = ROOT / "data" / "wheat_seeds.csv"
FIG_DIR = ROOT / "reports" / "figures"

FEATURE_LABELS = {
    "area": "Area",
    "perimeter": "Perimeter",
    "compactness": "Compactness",
    "kernel_length": "Kernel length",
    "kernel_width": "Kernel width",
    "asymmetry_coefficient": "Asymmetry coefficient",
    "groove_length": "Groove length",
}
COLORS = {"Kama": "#66c2a5", "Rosa": "#fc8d62", "Canadian": "#8da0cb"}

st.set_page_config(page_title="Wheat Seed Classifier", page_icon="🌾", layout="wide")


@st.cache_resource
def load_model():
    import tensorflow as tf  # imported here so the page shell loads fast

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_info():
    return json.loads(INFO_PATH.read_text())


@st.cache_data
def load_dataset():
    df = pd.read_csv(DATA_PATH)
    info = load_info()
    df["variety_name"] = df["variety"].map({i + 1: n for i, n in enumerate(info["class_names"])})
    return df


@st.cache_data
def pca_projection(df: pd.DataFrame, features: list):
    """Small numpy PCA so a new kernel can be placed on the same 2-D map as the training data."""
    X = df[features].to_numpy(dtype=float)
    mean, std = X.mean(0), X.std(0)
    Z = (X - mean) / std
    _, _, vt = np.linalg.svd(Z, full_matrices=False)
    components = vt[:2]
    return mean, std, components, Z @ components.T


def predict(rows: np.ndarray) -> np.ndarray:
    return load_model().predict(rows.astype("float32"), verbose=0)


info = load_info()
FEATURES = info["features"]
CLASSES = info["class_names"]
df = load_dataset()

# ---------------------------------------------------------------- header
st.title("🌾 Wheat Seed Variety Classifier")
st.write(
    "Enter the measurements of a wheat kernel and a **TensorFlow/Keras neural network** "
    "predicts whether it is **Kama**, **Rosa** or **Canadian** wheat."
)
m = info["test_metrics"]
c1, c2, c3 = st.columns(3)
c1.metric("Cross-validated accuracy (5-fold)", f"{m['cv5_accuracy_mean']:.1%}")
c1.caption(f"± {m['cv5_accuracy_std']:.1%} across 5 folds")
c2.metric("Held-out test accuracy", f"{m['test_accuracy']:.1%}")
c2.caption("on 32 unseen kernels")
c3.metric("Training data", "210 kernels")
c3.caption("70 per variety")

tab_single, tab_batch, tab_model = st.tabs(["🔍 Predict one kernel", "📄 Predict from CSV", "📊 About the model"])

# ---------------------------------------------------------------- single prediction
with tab_single:
    st.subheader("Kernel measurements")

    preset = st.radio(
        "Start from a typical kernel (then adjust the sliders):",
        ["Custom"] + CLASSES,
        horizontal=True,
    )
    means = df.groupby("variety_name")[FEATURES].mean()
    default = means.loc[preset] if preset != "Custom" else df[FEATURES].mean()

    left, right = st.columns([1, 1.25], gap="large")
    values = {}
    with left:
        for f in FEATURES:
            lo, hi = float(df[f].min()), float(df[f].max())
            pad = (hi - lo) * 0.15
            step = 0.001 if f == "compactness" else 0.01
            values[f] = st.slider(
                FEATURE_LABELS[f],
                min_value=round(lo - pad, 3),
                max_value=round(hi + pad, 3),
                value=round(float(default[f]), 3),
                step=step,
                format="%.3f" if f == "compactness" else "%.2f",
                key=f"{preset}_{f}",
            )

    x = np.array([[values[f] for f in FEATURES]])
    probs = predict(x)[0]
    pred = CLASSES[int(probs.argmax())]

    with right:
        st.markdown(f"### Prediction: **{pred}**")
        st.caption(f"The model is {probs.max():.1%} confident.")
        prob_df = pd.DataFrame({"Variety": CLASSES, "Probability": probs})
        fig = px.bar(
            prob_df, x="Probability", y="Variety", orientation="h", color="Variety",
            color_discrete_map=COLORS, range_x=[0, 1], text=prob_df["Probability"].map("{:.1%}".format),
        )
        fig.update_layout(showlegend=False, height=220, margin=dict(l=0, r=10, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

        outside = [FEATURE_LABELS[f] for f in FEATURES if not df[f].min() <= values[f] <= df[f].max()]
        if outside:
            st.warning(
                "These values are outside the range seen in training, so treat the prediction "
                "with caution: " + ", ".join(outside)
            )

        mean, std, comps, proj = pca_projection(df, FEATURES)
        new_pt = ((x[0] - mean) / std) @ comps.T
        map_df = pd.DataFrame({"PC1": proj[:, 0], "PC2": proj[:, 1], "Variety": df["variety_name"]})
        fig2 = px.scatter(
            map_df, x="PC1", y="PC2", color="Variety", color_discrete_map=COLORS, opacity=0.55,
            title="Where your kernel sits among the 210 training kernels",
        )
        fig2.add_scatter(
            x=[new_pt[0]], y=[new_pt[1]], mode="markers", name="Your kernel",
            marker=dict(symbol="star", size=20, color="black", line=dict(width=1, color="white")),
        )
        fig2.update_layout(height=360, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig2, width="stretch")

# ---------------------------------------------------------------- batch prediction
with tab_batch:
    st.subheader("Predict many kernels at once")
    st.write(
        "Upload a CSV with these 7 columns: " + ", ".join(f"`{f}`" for f in FEATURES)
        + ". Any extra columns are kept but not used."
    )
    template = df[FEATURES].sample(5, random_state=1).reset_index(drop=True)
    st.download_button(
        "Download an example CSV", template.to_csv(index=False), "example_kernels.csv", "text/csv"
    )
    upload = st.file_uploader("Choose a CSV file", type="csv")
    if upload is not None:
        try:
            batch = pd.read_csv(upload)
            missing = [f for f in FEATURES if f not in batch.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                clean = batch[FEATURES].apply(pd.to_numeric, errors="coerce")
                bad = clean.isna().any(axis=1)
                if bad.any():
                    st.warning(f"{int(bad.sum())} row(s) have missing or non-numeric values and were skipped.")
                good = batch.loc[~bad].copy()
                if len(good):
                    p = predict(clean.loc[~bad].to_numpy())
                    good["predicted_variety"] = [CLASSES[i] for i in p.argmax(1)]
                    good["confidence"] = p.max(1).round(3)
                    for i, c in enumerate(CLASSES):
                        good[f"prob_{c}"] = p[:, i].round(3)
                    st.success(f"Predicted {len(good)} kernel(s).")
                    st.dataframe(good, width="stretch")
                    st.plotly_chart(
                        px.histogram(good, x="predicted_variety", color="predicted_variety",
                                     color_discrete_map=COLORS, category_orders={"predicted_variety": CLASSES},
                                     title="Predicted varieties in your file"),
                        width="stretch",
                    )
                    st.download_button(
                        "Download predictions", good.to_csv(index=False), "predictions.csv", "text/csv"
                    )
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read that file: {e}")

# ---------------------------------------------------------------- model info
with tab_model:
    st.subheader("How the model was built")
    p = info["params"]
    st.markdown(
        f"""
- **Model:** feed-forward neural network (TensorFlow/Keras). Raw measurements → Normalization layer →
  hidden layers of {', '.join(str(u) for u in p['hidden_units'])} ReLU units with {p['dropout']:.0%} dropout →
  softmax over 3 varieties.
- **Training:** Adam optimizer (learning rate {p['learning_rate']}), early stopping on validation loss.
- **Experiment tracking:** 6 configurations were tracked with **MLflow**. This one
  (`{p['mlflow_run_name']}`) had the best validation accuracy and was selected for deployment.
- **Data:** UCI Seeds dataset, 210 X-rayed wheat kernels (70 Kama, 70 Rosa, 70 Canadian).
"""
    )
    figs = [
        ("feature_distributions.png", "Feature distributions by variety"),
        ("pca_scatter.png", "PCA view of the dataset"),
        ("experiment_comparison.png", "MLflow experiments compared"),
        ("learning_curves.png", "Learning curves of the selected model"),
        ("confusion_matrix.png", "Confusion matrix on the test set"),
        ("correlation_heatmap.png", "Feature correlations"),
    ]
    cols = st.columns(2)
    for i, (fname, caption) in enumerate(figs):
        path = FIG_DIR / fname
        if path.exists():
            cols[i % 2].image(str(path), caption=caption, width="stretch")
