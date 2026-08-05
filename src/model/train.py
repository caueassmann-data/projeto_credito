"""Model training: compares XGBoost vs. RandomForest and saves the best one.

Faithful port of the original ``treinar_modelo.py`` -- same preprocessing,
same 70/30 split with ``random_state=42``, same 5-fold cross-validation,
same hyperparameters, same 15% business-rule decision threshold, same
macro-F1 selection criterion. Only the names/comments are translated to
English and paths are resolved via ``src.paths`` instead of hardcoded
relative strings.

This module is not invoked automatically by any other phase of the
project: the currently shipped ``models/*.pkl`` files were produced by
the original script against a specific (unseeded, since-regenerated-many-
times) synthetic population, and retraining here would silently invalidate
the metrics documented in the README. Run this manually only if you want
to regenerate the model against a fresh dataset.
"""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

from src.paths import DATASET_CSV, MODEL_COLUMNS_PKL, MODEL_PKL, REPORTS_DIR

DECISION_THRESHOLD = 0.15


def train_and_compare() -> None:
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
        "XGBoost": XGBClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, eval_metric="logloss"
        ),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
    }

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
        print(f"Test performance (15% threshold): ROC-AUC={auc:.4f}")
        print(f"\nClassification report ({name}):")
        print(classification_report(y_test, y_pred))

        results[name] = {"model": model, "auc": auc, "y_proba": y_proba, "y_pred": y_pred}

    f1_scores = {name: f1_score(y_test, res["y_pred"], average="macro") for name, res in results.items()}
    best_model_name = max(f1_scores, key=f1_scores.get)
    print(f"\n>>> Winner: {best_model_name} (macro F1: {f1_scores[best_model_name]:.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for i, (name, res) in enumerate(results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i])
        axes[i].set_title(f"Confusion matrix: {name} (15% threshold)")
        axes[i].set_ylabel("Actual")
        axes[i].set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "ml_comparacao_modelos.png")

    joblib.dump(results[best_model_name]["model"], MODEL_PKL)
    joblib.dump(X.columns.tolist(), MODEL_COLUMNS_PKL)
    print(f"\nSaved '{best_model_name}' as {MODEL_PKL.name}")


if __name__ == "__main__":
    try:
        train_and_compare()
    except Exception as exc:
        print(f"Training error: {exc}")
