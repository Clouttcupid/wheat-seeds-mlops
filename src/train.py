"""Train the Wheat-Seeds classifier and track every experiment with MLflow.

Run from the project root:
    python src/train.py

Then open the MLflow dashboard:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

sys.path.append(str(Path(__file__).resolve().parent))
from pipeline import (  # noqa: E402
    CLASS_NAMES,
    FIG_DIR,
    ROOT,
    build_model,
    cross_validate,
    load_data,
    save_model,
    set_seed,
    split_data,
    train_model,
)

EXPERIMENT_NAME = "wheat-seeds-classifier"

# Each dictionary is one experiment (one MLflow run).
EXPERIMENTS = [
    {"hidden_units": (16,), "dropout": 0.0, "learning_rate": 1e-3},
    {"hidden_units": (32, 16), "dropout": 0.0, "learning_rate": 1e-3},
    {"hidden_units": (32, 16), "dropout": 0.2, "learning_rate": 1e-3},
    {"hidden_units": (64, 32), "dropout": 0.3, "learning_rate": 1e-3},
    {"hidden_units": (32, 16), "dropout": 0.2, "learning_rate": 1e-2},
    {"hidden_units": (64, 32, 16), "dropout": 0.2, "learning_rate": 5e-4},
]


def plot_learning_curves(history, path: Path, title: str) -> None:
    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h["loss"], label="train")
    axes[0].plot(h["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[1].plot(h["accuracy"], label="train")
    axes[1].plot(h["val_accuracy"], label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_experiment_comparison(results: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(results))
    ax.bar(x - 0.2, results["val_accuracy"], width=0.4, label="validation accuracy")
    ax.bar(x + 0.2, results["test_accuracy"], width=0.4, label="test accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(results["run_name"], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0.7, 1.02)
    ax.set_ylabel("Accuracy")
    ax.set_title("MLflow experiments compared")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_name(cfg: dict) -> str:
    layers = "-".join(str(u) for u in cfg["hidden_units"])
    return f"mlp_{layers}_do{cfg['dropout']}_lr{cfg['learning_rate']}"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    # Keep artifacts in <project>/mlruns no matter which folder we run from
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    print(f"Train: {len(X_train)}  Validation: {len(X_val)}  Test: {len(X_test)}")

    rows, trained = [], []
    for cfg in EXPERIMENTS:
        set_seed()
        name = run_name(cfg)
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({
                "hidden_units": str(cfg["hidden_units"]),
                "n_hidden_layers": len(cfg["hidden_units"]),
                "dropout": cfg["dropout"],
                "learning_rate": cfg["learning_rate"],
                "batch_size": 16,
                "max_epochs": 200,
                "early_stopping_patience": 25,
                "optimizer": "adam",
                "train_rows": len(X_train),
            })

            model = build_model(X_train, **cfg)
            history = train_model(model, X_train, y_train, X_val, y_val)

            # Per-epoch curves show up as charts inside the MLflow UI
            for epoch, (l, a, vl, va) in enumerate(zip(
                history.history["loss"], history.history["accuracy"],
                history.history["val_loss"], history.history["val_accuracy"],
            )):
                mlflow.log_metrics(
                    {"train_loss": l, "train_accuracy": a, "val_loss_epoch": vl, "val_accuracy_epoch": va},
                    step=epoch,
                )

            val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
            y_pred = model.predict(X_test, verbose=0).argmax(axis=1)
            test_acc = accuracy_score(y_test, y_pred)
            test_f1 = f1_score(y_test, y_pred, average="macro")
            mlflow.log_metrics({
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "test_accuracy": test_acc,
                "test_f1_macro": test_f1,
                "epochs_trained": len(history.history["loss"]),
            })

            with tempfile.TemporaryDirectory() as tmp:
                curve = Path(tmp) / "learning_curves.png"
                plot_learning_curves(history, curve, name)
                mlflow.log_artifact(str(curve))
                cm_path = Path(tmp) / "confusion_matrix.png"
                plot_confusion_matrix(y_test, y_pred, cm_path)
                mlflow.log_artifact(str(cm_path))
                model_path = Path(tmp) / "model.keras"
                model.save(model_path)
                mlflow.log_artifact(str(model_path), artifact_path="model")

            print(f"{name:40s} val_acc={val_acc:.3f} val_loss={val_loss:.3f} test_acc={test_acc:.3f}")
            rows.append({
                "run_name": name, "run_id": run.info.run_id,
                "val_accuracy": val_acc, "val_loss": val_loss,
                "test_accuracy": test_acc, "test_f1_macro": test_f1,
            })
            trained.append((cfg, model, history, y_pred))

    results = pd.DataFrame(rows)
    results.to_csv(ROOT / "reports" / "experiment_results.csv", index=False)
    plot_experiment_comparison(results, FIG_DIR / "experiment_comparison.png")

    # Pick the winner on VALIDATION data only (the test set stays untouched for the final score)
    best_idx = results.sort_values(["val_accuracy", "val_loss"], ascending=[False, True]).index[0]
    cfg, model, history, y_pred = trained[best_idx]
    best = results.loc[best_idx]
    print(f"\nBest run: {best['run_name']}  (test accuracy {best['test_accuracy']:.3f})")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    plot_learning_curves(history, FIG_DIR / "learning_curves.png", f"Best model: {best['run_name']}")
    plot_confusion_matrix(y_test, y_pred, FIG_DIR / "confusion_matrix.png")

    print("Running 5-fold cross-validation on the best configuration...")
    cv_mean, cv_std, cv_scores = cross_validate(df, cfg)
    print(f"5-fold CV accuracy: {cv_mean:.3f} +/- {cv_std:.3f}  {[round(s, 3) for s in cv_scores]}")

    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.set_tag("selected_for_deployment", "true")
        mlflow.log_metrics({"cv5_accuracy_mean": cv_mean, "cv5_accuracy_std": cv_std})

    save_model(
        model,
        metrics={
            "test_accuracy": round(float(best["test_accuracy"]), 4),
            "test_f1_macro": round(float(best["test_f1_macro"]), 4),
            "val_accuracy": round(float(best["val_accuracy"]), 4),
            "cv5_accuracy_mean": round(cv_mean, 4),
            "cv5_accuracy_std": round(cv_std, 4),
        },
        params={
            "hidden_units": list(cfg["hidden_units"]),
            "dropout": cfg["dropout"],
            "learning_rate": cfg["learning_rate"],
            "mlflow_run_id": best["run_id"],
            "mlflow_run_name": best["run_name"],
        },
    )
    print("Saved model to model/wheat_seeds_model.keras")


if __name__ == "__main__":
    main()
