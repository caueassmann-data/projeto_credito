"""LinkedIn-ready 2x2 model summary dashboard. Port of ``gerar_post_linkedin.py``."""

from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split

from src.model.registry import DECISION_THRESHOLD
from src.paths import DATASET_CSV, MODEL_COLUMNS_PKL, MODEL_PKL, REPORTS_DIR

FEATURE_LABELS = {
    "score_bureau": "Score Bureau",
    "maior_atraso_historico": "Atraso Histórico",
    "comprometimento_renda": "Compromet. Renda",
    "taxa_utilizacao_limite": "Uso do Limite",
    "tendencia_gastos_recente": "Tendência Gastos",
    "renda_mensal_declarada": "Renda Mensal",
    "idade": "Idade",
    "tempo_emprego_atual_meses": "Tempo Emprego",
}


def generate_linkedin_dashboard() -> None:
    print("Generating LinkedIn dashboard...")
    df = pd.read_csv(DATASET_CSV)
    model = joblib.load(MODEL_PKL)
    model_columns = joblib.load(MODEL_COLUMNS_PKL)

    cols_to_drop = ["id_solicitacao", "id_cliente", "data_solicitacao"]
    df_ml = df.drop(columns=cols_to_drop)
    df_ml = pd.get_dummies(df_ml, columns=["estado_civil", "nivel_escolaridade"])
    X = df_ml.drop(columns=["target_inadimplencia"])[model_columns]
    y = df_ml["target_inadimplencia"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba > DECISION_THRESHOLD).astype(int)

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    fig.patch.set_facecolor("#f0f2f6")

    sns.countplot(
        x="target_inadimplencia", data=df, palette="viridis", ax=axes[0, 0],
        hue="target_inadimplencia", legend=False,
    )
    axes[0, 0].set_title("Distribuição de Inadimplência no Banco", fontsize=14, fontweight="bold", pad=15)
    axes[0, 0].set_xlabel("0 = Bom Pagador | 1 = Inadimplente")
    axes[0, 0].set_ylabel("Quantidade de Clientes")

    feature_importances = pd.Series(model.feature_importances_, index=model_columns)
    feature_importances.index = [FEATURE_LABELS.get(x, x) for x in feature_importances.index]
    feature_importances.nlargest(8).sort_values().plot(kind="barh", color="#3498db", ax=axes[0, 1])
    axes[0, 1].set_title("Top 8 Variáveis Decisivas (Feature Importance)", fontsize=14, fontweight="bold", pad=15)
    axes[0, 1].set_xlabel("Peso da Variável no Modelo")

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1, 0], cbar=False)
    axes[1, 0].set_title("Matriz de Confusão (Regua 15%)", fontsize=14, fontweight="bold", pad=15)
    axes[1, 0].set_ylabel("Realidade")
    axes[1, 0].set_xlabel("Previsão do Modelo")

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    axes[1, 1].plot(fpr, tpr, color="#e74c3c", lw=3, label=f"AUC = {roc_auc:.2f}")
    axes[1, 1].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    axes[1, 1].set_title("Curva ROC: Capacidade Preditiva", fontsize=14, fontweight="bold", pad=15)
    axes[1, 1].set_xlabel("Taxa de Falsos Positivos")
    axes[1, 1].set_ylabel("Taxa de Verdadeiros Positivos")
    axes[1, 1].legend(loc="lower right")

    plt.suptitle("Dashboard de Modelagem de Risco de Crédito - Case Final", fontsize=22, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(REPORTS_DIR / "dashboard_linkedin.png", dpi=300, bbox_inches="tight")
    print("\nDone: reports/figures/dashboard_linkedin.png")


if __name__ == "__main__":
    generate_linkedin_dashboard()
