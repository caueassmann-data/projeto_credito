"""Exploratory data analysis plots. Port of ``eda_analise.py``."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.paths import DATASET_CSV, REPORTS_DIR

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = [10, 6]


def perform_eda() -> None:
    print("Loading dataset for analysis...")
    df = pd.read_csv(DATASET_CSV)

    print("\n--- Summary statistics ---")
    print(df.describe())

    plt.figure()
    sns.countplot(x="target_inadimplencia", data=df, hue="target_inadimplencia", palette="viridis", legend=False)
    plt.title("Default Distribution (0 = Good, 1 = Bad)")
    plt.savefig(REPORTS_DIR / "eda_distribuicao_target.png")

    plt.figure()
    sns.boxplot(
        x="target_inadimplencia", y="renda_mensal_declarada", data=df,
        hue="target_inadimplencia", palette="magma", legend=False,
    )
    plt.title("Monthly Income vs. Default")
    plt.ylim(0, 30000)
    plt.savefig(REPORTS_DIR / "eda_renda_vs_target.png")

    plt.figure()
    sns.boxplot(
        x="target_inadimplencia", y="score_bureau", data=df,
        hue="target_inadimplencia", palette="coolwarm", legend=False,
    )
    plt.title("Bureau Score vs. Default")
    plt.savefig(REPORTS_DIR / "eda_score_vs_target.png")

    plt.figure(figsize=(12, 8))
    cols_to_analyze = [
        "target_inadimplencia", "idade", "renda_mensal_declarada",
        "score_bureau", "maior_atraso_historico", "comprometimento_renda",
        "qtd_transacoes_90d", "dias_relacionamento",
    ]
    corr = df[cols_to_analyze].corr()
    sns.heatmap(corr, annot=True, cmap="RdBu", fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "eda_correlacao.png")

    print("\nDone. Generated plots in reports/figures/:")
    print("- eda_distribuicao_target.png\n- eda_renda_vs_target.png\n- eda_score_vs_target.png\n- eda_correlacao.png")


if __name__ == "__main__":
    try:
        perform_eda()
    except Exception as exc:
        print(f"EDA error: {exc}")
