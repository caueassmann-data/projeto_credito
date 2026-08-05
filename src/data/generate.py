"""Synthetic banking data generation.

Ports the original ``generate_data.py`` script. The generated tables and
their columns keep their original Portuguese names on purpose: they model
a fictional Brazilian bank's schema and every downstream consumer
(``src/data/extract.py``, the trained model's column names) already
speaks that vocabulary -- renaming them would just move the
English/Portuguese boundary without fixing anything. Function and
variable names, and comments, are in English per the project's new-code
convention.

Unlike the original script, generation is now seeded for reproducibility
and is importable (``generate_all``) rather than only runnable as a
script -- both are needed by ``src/monitoring/simulate_drift.py`` (Fase 5)
to produce repeatable synthetic batches. This does NOT retroactively
change the population that produced the currently shipped model: the
committed ``data/dataset_credito_consolidado.csv`` and ``models/*.pkl``
were generated before this refactor and are kept as-is (see README
"Roadmap").
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta

import pandas as pd
from faker import Faker

from src.data.db import get_engine

DEFAULT_SEED = 42


def _faker(seed: int) -> Faker:
    fake = Faker("pt_BR")
    Faker.seed(seed)
    return fake


def generate_customers(num_customers: int = 2000, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Generate the ``clientes`` (customers) table."""
    rng = random.Random(seed)
    fake = _faker(seed)
    rows = []
    for i in range(1, num_customers + 1):
        rows.append(
            {
                "id_cliente": i,
                "idade": rng.randint(18, 75),
                "estado_civil": rng.choice(["Solteiro", "Casado", "Divorciado", "Viúvo"]),
                "nivel_escolaridade": rng.choice(
                    ["Fundamental", "Médio", "Superior", "Pós-Graduação"]
                ),
                "profissao": fake.job(),
                "renda_mensal_declarada": round(rng.uniform(1500, 25000), 2),
                "tempo_emprego_atual_meses": rng.randint(0, 240),
                "estado_residencia": fake.state_abbr(),
                "quantidade_dependentes": rng.randint(0, 4),
            }
        )
    return pd.DataFrame(rows)


def generate_accounts(customers: pd.DataFrame, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Generate the ``contas`` (accounts) table, 1-2 accounts per customer."""
    rng = random.Random(seed + 1)
    fake = _faker(seed + 1)
    rows = []
    account_id = 1
    for customer_id in customers["id_cliente"]:
        for _ in range(rng.randint(1, 2)):
            rows.append(
                {
                    "id_conta": account_id,
                    "id_cliente": customer_id,
                    "tipo_conta": rng.choice(["Corrente", "Poupança", "Salário"]),
                    "data_abertura": fake.date_between(start_date="-10y", end_date="today"),
                    "saldo_atual": round(rng.uniform(0, 50000), 2),
                    "limite_cheque_especial": rng.choice([0, 500, 1000, 2000, 5000]),
                }
            )
            account_id += 1
    return pd.DataFrame(rows)


def generate_transactions(accounts: pd.DataFrame, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Generate the ``transacoes_conta`` (account transactions) table."""
    rng = random.Random(seed + 2)
    fake = _faker(seed + 2)
    rows = []
    transaction_id = 1
    for account_id in accounts["id_conta"]:
        for _ in range(rng.randint(5, 20)):
            rows.append(
                {
                    "id_transacao": transaction_id,
                    "id_conta": account_id,
                    "data_hora_transacao": fake.date_time_between(start_date="-90d", end_date="now"),
                    "tipo_transacao": rng.choice(["Pix", "TED", "Boleto", "Débito"]),
                    "natureza": rng.choice(["Entrada", "Saída"]),
                    "valor": round(rng.uniform(10, 5000), 2),
                    "categoria": rng.choice(
                        ["Alimentação", "Lazer", "Saúde", "Transporte", "Serviços"]
                    ),
                }
            )
            transaction_id += 1
    return pd.DataFrame(rows)


def generate_internal_history(customers: pd.DataFrame, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Generate the ``historico_credito_interno`` (internal credit history) table."""
    rng = random.Random(seed + 3)
    rows = []
    contract_id = 1
    for customer_id in customers["id_cliente"]:
        if rng.random() > 0.3:  # ~70% of customers have prior internal history
            total_installments = rng.choice([12, 24, 36, 48])
            rows.append(
                {
                    "id_contrato": contract_id,
                    "id_cliente": customer_id,
                    "tipo_modalidade": rng.choice(["Cartão", "Financiamento Auto", "Pessoal"]),
                    "valor_financiado": round(rng.uniform(1000, 50000), 2),
                    "saldo_devedor_atual": round(rng.uniform(0, 10000), 2),
                    "total_parcelas": total_installments,
                    "parcelas_pagas": rng.randint(0, total_installments),
                    "maior_atraso_historico_dias": rng.randint(0, 120),
                    "status_contrato": rng.choice(["Ativo", "Quitado", "Em Atraso"]),
                }
            )
            contract_id += 1
    return pd.DataFrame(rows)


def generate_bureau(customers: pd.DataFrame, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Generate the ``bureau_externo`` (external credit bureau) table."""
    rng = random.Random(seed + 4)
    rows = []
    for i, customer_id in enumerate(customers["id_cliente"]):
        rows.append(
            {
                "id_consulta": i + 1,
                "id_cliente": customer_id,
                "data_consulta": datetime.now() - timedelta(days=rng.randint(0, 30)),
                "score_bureau": rng.randint(200, 1000),
                "qtd_apontamentos_negativos": rng.randint(0, 5),
                "valor_total_negativado": round(rng.uniform(0, 10000), 2) if rng.random() > 0.8 else 0,
                "consultas_cpf_ultimos_90d": rng.randint(0, 10),
            }
        )
    return pd.DataFrame(rows)


def generate_credit_applications(
    customers: pd.DataFrame, seed: int = DEFAULT_SEED, drift_strength: float = 0.0
) -> pd.DataFrame:
    """Generate the ``solicitacoes_credito`` (credit applications) table.

    ``drift_strength`` shifts the simplistic income/age-based default
    score used to derive the target label. It defaults to 0 (no drift,
    matching the original script's behaviour) and is only used by
    ``src/monitoring/simulate_drift.py`` to simulate a riskier population
    arriving over time.
    """
    rng = random.Random(seed + 5)
    rows = []
    for i, (customer_id, income, age) in enumerate(
        zip(customers["id_cliente"], customers["renda_mensal_declarada"], customers["idade"])
    ):
        risk_score = (income / 5000) + (age / 20) - drift_strength
        target = 1 if risk_score < 2.5 and rng.random() > 0.4 else 0
        rows.append(
            {
                "id_solicitacao": i + 1,
                "id_cliente": customer_id,
                "data_solicitacao": datetime.now(),
                "valor_solicitado": round(rng.uniform(1000, 20000), 2),
                "prazo_meses": rng.choice([6, 12, 18, 24]),
                "finalidade_declarada": rng.choice(["Reforma", "Dívidas", "Viagem", "Consumo"]),
                "target_inadimplencia": target,
            }
        )
    return pd.DataFrame(rows)


def generate_all(
    num_customers: int = 2000, seed: int = DEFAULT_SEED, drift_strength: float = 0.0
) -> dict[str, pd.DataFrame]:
    """Generate every table needed by ``src/data/extract.py``."""
    customers = generate_customers(num_customers, seed)
    accounts = generate_accounts(customers, seed)
    transactions = generate_transactions(accounts, seed)
    internal_history = generate_internal_history(customers, seed)
    bureau = generate_bureau(customers, seed)
    credit_applications = generate_credit_applications(customers, seed, drift_strength)
    return {
        "clientes": customers,
        "contas": accounts,
        "transacoes_conta": transactions,
        "historico_credito_interno": internal_history,
        "bureau_externo": bureau,
        "solicitacoes_credito": credit_applications,
    }


def main() -> None:
    tables = generate_all()
    engine = get_engine()
    for name, df in tables.items():
        print(f"Writing table {name} ({len(df)} rows)...")
        df.to_sql(name, engine, if_exists="replace", index=False)
    print("\nDone. All tables generated and written successfully.")


if __name__ == "__main__":
    main()
