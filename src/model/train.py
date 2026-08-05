"""Model training: compares XGBoost vs. RandomForest and saves the best one.

Faithful port of the original ``treinar_modelo.py`` -- same preprocessing,
same 70/30 split with ``random_state=42``, same 5-fold cross-validation,
same hyperparameters, same 15% business-rule decision threshold, same
macro-F1 selection criterion. Only the names/comments are translated to
English and paths are resolved via ``src.paths`` instead of hardcoded
relative strings.

Every run is now also logged to MLflow (params, metrics, and -- for the
winning model -- the model artifact plus the exact column list it
expects, registered under ``MLFLOW_MODEL_NAME`` and pointed to by the
``"staging"`` alias). See ``src.model.mlflow_tracking`` for why a local
MLflow store, rather than jumping straight to Azure ML, was the
starting point.

This module is not invoked automatically by any other phase of the
project: the currently shipped ``models/*.pkl`` files were produced by
the original script against a specific (unseeded, since-regenerated-many-
times) synthetic population, and retraining here would silently invalidate
the metrics documented in the README. Run this manually only if you want
to regenerate the model against a fresh dataset -- and even then, the
default model-loading path (``ModelRegistry.load()``) still reads
``models/*.pkl`` unless ``MODEL_SOURCE=mlflow`` is set, so registering a
new MLflow model version doesn't silently change what the API serves.
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

from src.model.mlflow_tracking import configure_mlflow, get_client
from src.paths import DATASET_CSV, MLFLOW_MODEL_NAME, MODEL_COLUMNS_PKL, MODEL_PKL, REPORTS_DIR

DECISION_THRESHOLD = 0.15

MODEL_PARAMS = {
    "XGBoost": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 5,
        "random_state": 42,
        "eval_metric": "logloss",
    },
    "RandomForest": {"n_estimators": 100, "max_depth": 10, "random_state": 42},
}


def train_and_compare(log_to_mlflow: bool = True) -> str:
    """Train, compare, and save the best model. Returns its name."""
    print("Loading dataset...")
    df = pd.read_csv(DATASET_CSV)

    cols_to_drop = ["id_solicitacao", "id_cliente", "data_solicitacao"]
    df_ml = df.drop(columns=cols_to_drop)
    df_ml = pd.get_dummies(df_ml, columns=["estado_civil", "nivel_escolaridade"])

    X = df_ml.drop(columns=["target_inadimplencia"])
    y = df_ml["target_inadimplencia"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"Split: train={len(X_train)}, test={len(X_test)}")

    models = {
        "XGBoost": XGBClassifier(**MODEL_PARAMS["XGBoost"]),
        "RandomForest": RandomForestClassifier(**MODEL_PARAMS["RandomForest"]),
    }

    if log_to_mlflow:
        configure_mlflow()

    results = {}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        print(f"\n--- Evaluating model: {name} ---")
        cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring="roc_auc")
        print(f"Cross-validation ROC-AUC (5 folds): {cv_scores.mean():.4f}")

        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba > DECISION_THRESHOLD).astype(int)

        auc = roc_auc_score(y_test, y_proba)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        recall_defaulters = recall_score(y_test, y_pred, pos_label=1)
        precision_defaulters = precision_score(y_test, y_pred, pos_label=1, zero_division=0)

        print(f"Test performance (15% threshold): ROC-AUC={auc:.4f}")
        print(f"\nClassification report ({name}):")
        print(classification_report(y_test, y_pred))

        if log_to_mlflow:
            with mlflow.start_run(run_name=name):
                mlflow.log_params(MODEL_PARAMS[name])
                mlflow.log_param("decision_threshold", DECISION_THRESHOLD)
                mlflow.log_metrics(
                    {
                        "cv_roc_auc_mean": cv_scores.mean(),
                        "test_roc_auc": auc,
                        "test_macro_f1": macro_f1,
                        "test_recall_defaulters": recall_defaulters,
                        "test_precision_defaulters": precision_defaulters,
                    }
                )

        results[name] = {
            "model": model,
            "auc": auc,
            "macro_f1": macro_f1,
            "recall_defaulters": recall_defaulters,
            "precision_defaulters": precision_defaulters,
            "y_proba": y_proba,
            "y_pred": y_pred,
        }

    best_model_name = max(results, key=lambda name: results[name]["macro_f1"])
    print(f"\n>>> Winner: {best_model_name} (macro F1: {results[best_model_name]['macro_f1']:.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for i, (name, res) in enumerate(results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i])
        axes[i].set_title(f"Confusion matrix: {name} (15% threshold)")
        axes[i].set_ylabel("Actual")
        axes[i].set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "ml_comparacao_modelos.png")

    winner = results[best_model_name]
    _save_model_artifacts(winner["model"], X.columns.tolist())

    if log_to_mlflow:
        _register_winning_model(best_model_name, winner, X.columns.tolist())

    return best_model_name


def _save_model_artifacts(model, model_columns: list[str]) -> None:
    joblib.dump(model, MODEL_PKL)
    joblib.dump(model_columns, MODEL_COLUMNS_PKL)
    print(f"\nSaved model to {MODEL_PKL.name} ({MODEL_PKL})")


def _register_winning_model(name: str, winner: dict, model_columns: list[str]) -> None:
    """Log the winning model as an MLflow artifact, register a new version
    in the Model Registry, and point the "staging" alias at it.

    Registering under "staging" (not "production") is deliberate: this
    mirrors real MLOps practice where a newly trained candidate needs a
    separate promotion step -- automatic or human-approved -- before it
    serves live traffic. ``src.model.registry.ModelRegistry`` never reads
    this automatically; it keeps loading ``models/*.pkl`` unless
    ``MODEL_SOURCE=mlflow`` is set.
    """
    with mlflow.start_run(run_name=f"{name}-selected"):
        mlflow.log_params(MODEL_PARAMS[name])
        mlflow.log_metrics(
            {
                "test_roc_auc": winner["auc"],
                "test_macro_f1": winner["macro_f1"],
                "test_recall_defaulters": winner["recall_defaulters"],
                "test_precision_defaulters": winner["precision_defaulters"],
            }
        )
        mlflow.log_dict({"columns": model_columns}, "model_columns.json")
        mlflow.sklearn.log_model(sk_model=winner["model"], name="model", registered_model_name=MLFLOW_MODEL_NAME)

    client = get_client()
    versions = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}'")
    newest_version = max(versions, key=lambda v: int(v.version)).version
    client.set_registered_model_alias(MLFLOW_MODEL_NAME, "staging", newest_version)
    print(f"\nRegistered {MLFLOW_MODEL_NAME} v{newest_version}, aliased 'staging'.")


if __name__ == "__main__":
    try:
        train_and_compare()
    except Exception as exc:
        print(f"Training error: {exc}")
