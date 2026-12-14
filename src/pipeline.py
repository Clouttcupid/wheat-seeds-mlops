"""Shared building blocks for the Wheat-Seeds end-to-end deep learning pipeline.

Stages: load data -> split -> build Keras model -> train -> evaluate -> save.
Both the training script (src/train.py) and the notebook import from here,
so the same code is used everywhere.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "wheat_seeds.csv"
MODEL_DIR = ROOT / "model"
FIG_DIR = ROOT / "reports" / "figures"

FEATURES = [
    "area",
    "perimeter",
    "compactness",
    "kernel_length",
    "kernel_width",
    "asymmetry_coefficient",
    "groove_length",
]
TARGET = "variety"
# UCI labels: 1 = Kama, 2 = Rosa, 3 = Canadian
CLASS_NAMES = ["Kama", "Rosa", "Canadian"]

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Make runs reproducible (same split, same weights, same results)."""
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["variety_name"] = df[TARGET].map({i + 1: n for i, n in enumerate(CLASS_NAMES)})
    return df


def split_data(df: pd.DataFrame, seed: int = SEED):
    """Stratified 70 / 15 / 15 split into train, validation and test sets."""
    X = df[FEATURES].to_numpy(dtype="float32")
    y = (df[TARGET].to_numpy() - 1).astype("int32")  # labels 1-3 -> 0-2
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_model(
    X_train: np.ndarray,
    hidden_units=(32, 16),
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Feed-forward neural network.

    A Normalization layer is learned from the training data and saved INSIDE
    the model, so the deployed app can send raw measurements straight in.
    """
    norm = keras.layers.Normalization(name="standardize")
    norm.adapt(X_train)

    inputs = keras.Input(shape=(len(FEATURES),), name="seed_measurements")
    x = norm(inputs)
    for i, units in enumerate(hidden_units):
        x = keras.layers.Dense(units, activation="relu", name=f"dense_{i + 1}")(x)
        if dropout > 0:
            x = keras.layers.Dropout(dropout, name=f"dropout_{i + 1}")(x)
    outputs = keras.layers.Dense(len(CLASS_NAMES), activation="softmax", name="variety")(x)

    model = keras.Model(inputs, outputs, name="wheat_seed_classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(model, X_train, y_train, X_val, y_val, epochs=200, batch_size=16):
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=25, restore_best_weights=True
    )
    return model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=0,
    )


def cross_validate(df: pd.DataFrame, cfg: dict, folds: int = 5, seed: int = SEED):
    """Stratified k-fold accuracy for one configuration.

    The test set only has 32 seeds, so one split can be lucky or unlucky.
    Cross-validation trains on 5 different splits and averages them, which
    gives a more trustworthy estimate of real-world accuracy.
    """
    from sklearn.model_selection import StratifiedKFold

    X = df[FEATURES].to_numpy(dtype="float32")
    y = (df[TARGET].to_numpy() - 1).astype("int32")
    scores = []
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in skf.split(X, y):
        set_seed(seed)
        X_tr, X_te, y_tr, y_te = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
        # carve a small validation set out of the training fold for early stopping
        X_tr, X_va, y_tr, y_va = train_test_split(
            X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=seed
        )
        model = build_model(X_tr, **cfg)
        train_model(model, X_tr, y_tr, X_va, y_va)
        scores.append(float((model.predict(X_te, verbose=0).argmax(1) == y_te).mean()))
    return float(np.mean(scores)), float(np.std(scores)), scores


def save_model(model, metrics: dict, params: dict, model_dir: Path = MODEL_DIR) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / "wheat_seeds_model.keras")
    meta = {
        "features": FEATURES,
        "class_names": CLASS_NAMES,
        "params": params,
        "test_metrics": metrics,
    }
    (model_dir / "model_info.json").write_text(json.dumps(meta, indent=2))
