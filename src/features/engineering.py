"""Canonical feature engineering for the credit risk model.

This module is the single source of truth for every derived feature and
for the mapping between clean, English API input and the exact column
names/order the trained model (``models/colunas_modelo.pkl``) expects.

Before this refactor the same math was duplicated in three places
(``extract_features.py`` in SQL, ``simular_credito.py`` in Python, and
``explicar_decisao.py``'s reindex logic) and two of those copies had
quietly drifted apart:

- ``extract_features.py`` computed the recent-spending trend in SQL as
  ``total_gastos_30d / (total_gastos_90d / 3.0)`` guarded by a
  ``CASE WHEN ... > 0`` (falling back to ``1``) -- this is the formula
  that actually produced the training data the shipped model learned
  from.
- ``simular_credito.py`` recomputed the same ratio in Python as
  ``total_gastos_30d / ((total_gastos_90d / 3.0) + 1)`` -- an extra
  ``+ 1`` in the denominator that silently shifts every simulated
  prediction away from what the model was trained on. This is a classic
  training/serving skew bug.

``compute_spending_trend`` below standardizes on the SQL/training
formula. Every caller (data extraction, the simulator CLI, the API, and
the monitoring/drift simulator) must go through this module instead of
recomputing features locally, which is what allowed the two formulas to
diverge in the first place.
"""

from __future__ import annotations

import joblib
import pandas as pd

from src.paths import MODEL_COLUMNS_PKL

# --- English (API-facing) -> legacy Portuguese column name mapping -------
# The trained model's columns are Portuguese (it was trained before this
# refactor and is not being retrained here -- see README "Roadmap"). New
# code speaks English; this map is the one and only place that bridges
# the two vocabularies.
FIELD_NAME_MAP: dict[str, str] = {
    "age": "idade",
    "monthly_income": "renda_mensal_declarada",
    "employment_months": "tempo_emprego_atual_meses",
    "dependents": "quantidade_dependentes",
    "bureau_score": "score_bureau",
    "negative_records_count": "qtd_apontamentos_negativos",
    "total_negative_amount": "valor_total_negativado",
    "cpf_inquiries_90d": "consultas_cpf_ultimos_90d",
    "worst_delinquency_days": "maior_atraso_historico",
    "internal_debt_balance": "saldo_devedor_interno",
    "relationship_days": "dias_relacionamento",
    "requested_amount": "valor_solicitado",
    "term_months": "prazo_meses",
    "spending_90d": "total_gastos_90d",
    "income_90d": "total_entradas_90d",
    "transactions_90d": "qtd_transacoes_90d",
    "spending_30d": "total_gastos_30d",
    "credit_limit_total": "limite_total",
    "account_balance_total": "saldo_total_contas",
}

# English category value -> Portuguese category value, used to build the
# exact one-hot columns the model was trained on (e.g. "estado_civil_Casado").
MARITAL_STATUS_MAP: dict[str, str] = {
    "single": "Solteiro",
    "married": "Casado",
    "divorced": "Divorciado",
    "widowed": "Viúvo",
}

EDUCATION_MAP: dict[str, str] = {
    "elementary": "Fundamental",
    "high_school": "Médio",
    "higher_education": "Superior",
    "postgraduate": "Pós-Graduação",
}

REQUIRED_FIELDS: tuple[str, ...] = tuple(FIELD_NAME_MAP.keys()) + (
    "marital_status",
    "education_level",
)


def compute_spending_trend(spending_30d: float, spending_90d: float) -> float:
    """Ratio of recent (30d) spending to the 90d monthly average.

    Mirrors the original SQL ``CASE WHEN`` guard in ``extract_features.py``
    -- the formula that actually generated the training data -- not the
    simulator's erroneous ``+ 1`` denominator. A ratio > 1 means the
    customer is spending more now than their recent average.
    """
    monthly_avg = spending_90d / 3.0
    if monthly_avg > 0:
        return spending_30d / monthly_avg
    return 1.0


def compute_credit_utilization(internal_debt_balance: float, credit_limit_total: float) -> float:
    """Share of the customer's total credit limit currently in use.

    Unchanged from the legacy implementation -- both duplicated copies
    already agreed on this formula.
    """
    return internal_debt_balance / (credit_limit_total + 1)


def compute_income_commitment(requested_amount: float, term_months: int, monthly_income: float) -> float:
    """Share of monthly income the estimated installment would consume.

    Unchanged from the legacy implementation -- both duplicated copies
    already agreed on this formula.
    """
    estimated_installment = (requested_amount * 1.05) / term_months
    return estimated_installment / (monthly_income + 1)


def load_model_columns() -> list[str]:
    """Load the exact column list/order the trained model expects."""
    return joblib.load(MODEL_COLUMNS_PKL)


def _validate(customer: dict) -> None:
    missing = [field for field in REQUIRED_FIELDS if field not in customer]
    if missing:
        raise KeyError(
            "Missing required customer fields for feature engineering: "
            f"{missing}. All fields must be supplied explicitly -- silently "
            "defaulting fields like transactions_90d/account_balance_total "
            "to 0 was the second bug this module was written to close."
        )


def build_model_features(customer: dict, model_columns: list[str] | None = None) -> pd.DataFrame:
    """Build a single-row DataFrame matching the model's expected schema.

    ``customer`` is a plain dict keyed by the English field names listed
    in ``REQUIRED_FIELDS`` (see ``FIELD_NAME_MAP`` and the category maps
    above). This is the one function every caller -- data extraction,
    the CLI simulator, the API, and the drift monitor -- should use to go
    from "clean input" to "exact model input", eliminating the
    duplicated/divergent logic that caused the training/serving skew bug.
    """
    _validate(customer)
    if model_columns is None:
        model_columns = load_model_columns()

    row: dict[str, float | int | str] = {
        pt_name: customer[en_name] for en_name, pt_name in FIELD_NAME_MAP.items()
    }

    row["tendencia_gastos_recente"] = compute_spending_trend(
        spending_30d=customer["spending_30d"], spending_90d=customer["spending_90d"]
    )
    row["taxa_utilizacao_limite"] = compute_credit_utilization(
        internal_debt_balance=customer["internal_debt_balance"],
        credit_limit_total=customer["credit_limit_total"],
    )
    row["comprometimento_renda"] = compute_income_commitment(
        requested_amount=customer["requested_amount"],
        term_months=customer["term_months"],
        monthly_income=customer["monthly_income"],
    )

    marital_status_pt = MARITAL_STATUS_MAP[customer["marital_status"]]
    education_level_pt = EDUCATION_MAP[customer["education_level"]]
    for value in MARITAL_STATUS_MAP.values():
        row[f"estado_civil_{value}"] = 1 if value == marital_status_pt else 0
    for value in EDUCATION_MAP.values():
        row[f"nivel_escolaridade_{value}"] = 1 if value == education_level_pt else 0

    df = pd.DataFrame([row])
    return df.reindex(columns=model_columns, fill_value=0)
