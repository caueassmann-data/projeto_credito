"""Feature extraction: joins the raw generated tables into the flat,
model-ready dataset (``data/dataset_credito_consolidado.csv``).

The original ``extract_features.py`` did these joins and aggregations in
T-SQL (``DATEDIFF``, ``ISNULL``, correlated subqueries), which only works
against SQL Server/Azure SQL. Since this project now supports SQLite as
the default backend (see ``src/data/db.py``), the joins/aggregations are
done in pandas instead -- this works identically against either backend
(SQLite or Azure) because it only relies on plain ``SELECT * FROM table``
reads, not any dialect-specific SQL syntax.

The derived ratio features (spending trend, credit utilization, income
commitment) are computed via ``src.features.engineering`` -- the same
functions used by the API and the CLI simulator -- so extraction can
never drift out of sync with inference again.
"""

from __future__ import annotations

import pandas as pd

from src.data.db import get_engine
from src.features.engineering import (
    compute_credit_utilization,
    compute_income_commitment,
    compute_spending_trend,
)
from src.paths import DATASET_CSV


def _read_table(engine, name: str) -> pd.DataFrame:
    return pd.read_sql(f"SELECT * FROM {name}", engine)


def extract_consolidated_data(engine=None) -> pd.DataFrame:
    if engine is None:
        engine = get_engine()

    print("Reading raw tables...")
    customers = _read_table(engine, "clientes")
    accounts = _read_table(engine, "contas")
    transactions = _read_table(engine, "transacoes_conta")
    internal_history = _read_table(engine, "historico_credito_interno")
    bureau = _read_table(engine, "bureau_externo")
    applications = _read_table(engine, "solicitacoes_credito")

    print("Joining base customer/bureau/internal-history features...")
    accounts["data_abertura"] = pd.to_datetime(accounts["data_abertura"])
    first_account_date = accounts.groupby("id_cliente")["data_abertura"].min()

    # A customer has at most one internal-history record (see
    # src/data/generate.py), so this is a safe 1:1 left join -- no
    # duplicate-row fan-out to guard against.
    history = internal_history[["id_cliente", "maior_atraso_historico_dias", "saldo_devedor_atual"]].rename(
        columns={
            "maior_atraso_historico_dias": "maior_atraso_historico",
            "saldo_devedor_atual": "saldo_devedor_interno",
        }
    )

    base = applications.merge(customers, on="id_cliente", how="left")
    base = base.merge(bureau, on="id_cliente", how="left")
    base = base.merge(history, on="id_cliente", how="left")
    base[["maior_atraso_historico", "saldo_devedor_interno"]] = base[
        ["maior_atraso_historico", "saldo_devedor_interno"]
    ].fillna(0)

    base["data_solicitacao"] = pd.to_datetime(base["data_solicitacao"])
    base = base.merge(
        first_account_date.rename("primeira_conta_data"), on="id_cliente", how="left"
    )
    base["dias_relacionamento"] = (base["data_solicitacao"] - base["primeira_conta_data"]).dt.days
    base = base.drop(columns=["primeira_conta_data"])

    print("Computing transaction behaviour/trend features...")
    transactions["data_hora_transacao"] = pd.to_datetime(transactions["data_hora_transacao"])
    tx = transactions.merge(accounts[["id_conta", "id_cliente"]], on="id_conta", how="left")

    recent_cutoff = pd.Timestamp.now() - pd.Timedelta(days=30)
    is_outflow = tx["natureza"] == "Saída"
    is_recent_outflow = is_outflow & (tx["data_hora_transacao"] >= recent_cutoff)

    tx["valor_saida_90d"] = tx["valor"].where(is_outflow, 0)
    tx["valor_entrada_90d"] = tx["valor"].where(tx["natureza"] == "Entrada", 0)
    tx["valor_saida_30d"] = tx["valor"].where(is_recent_outflow, 0)

    tx_agg = tx.groupby("id_cliente").agg(
        total_gastos_90d=("valor_saida_90d", "sum"),
        total_entradas_90d=("valor_entrada_90d", "sum"),
        qtd_transacoes_90d=("id_transacao", "count"),
        total_gastos_30d=("valor_saida_30d", "sum"),
    ).reset_index()

    print("Computing credit-limit utilization features...")
    limits_agg = accounts.groupby("id_cliente").agg(
        limite_total=("limite_cheque_especial", "sum"),
        saldo_total_contas=("saldo_atual", "sum"),
    ).reset_index()

    df_final = base.merge(tx_agg, on="id_cliente", how="left")
    df_final = df_final.merge(limits_agg, on="id_cliente", how="left")
    df_final = df_final.fillna(0)

    # Derived ratio features -- routed through the canonical feature module
    # so extraction can never silently diverge from inference again.
    df_final["tendencia_gastos_recente"] = df_final.apply(
        lambda row: compute_spending_trend(row["total_gastos_30d"], row["total_gastos_90d"]), axis=1
    )
    df_final["taxa_utilizacao_limite"] = compute_credit_utilization(
        df_final["saldo_devedor_interno"], df_final["limite_total"]
    )
    df_final["comprometimento_renda"] = compute_income_commitment(
        df_final["valor_solicitado"], df_final["prazo_meses"], df_final["renda_mensal_declarada"]
    )

    df_final = df_final.fillna(0)
    return df_final


def main() -> None:
    try:
        df = extract_consolidated_data()
        df.to_csv(DATASET_CSV, index=False)
        print(f"\nDone. Consolidated dataset saved to: {DATASET_CSV}")
        print("\nFirst rows:")
        print(df[["id_cliente", "idade", "renda_mensal_declarada", "score_bureau", "target_inadimplencia"]].head())
    except Exception as exc:
        print(f"Extraction error: {exc}")


if __name__ == "__main__":
    main()
