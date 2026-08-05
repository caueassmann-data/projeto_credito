"""Local, per-customer explainability report.

Ported from ``explicar_decisao.py``. Computes a simplified local feature
importance ("impact" = model feature importance x the customer's own
feature value) for a single prediction, translates the top factors into
LGPD-compliant customer-facing language, and returns a structured result
that both the CLI and the API's ``/explain`` endpoint can render.

This is a simplified, didactic stand-in for a real explainability method
(e.g. SHAP) -- it reuses each feature's *global* importance from the
trained RandomForest, not a true per-instance attribution. That tradeoff
is inherited from the original script and kept as-is here; a genuine SHAP
integration is a reasonable future upgrade, not something this refactor
attempts.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.explain.translations import FEATURE_TRANSLATIONS
from src.features.engineering import build_model_features
from src.model.registry import DECISION_THRESHOLD, ModelRegistry

TOP_FACTORS_COUNT = 3


@dataclass
class ExplanationFactor:
    feature_key: str
    description: str
    impact_score: float


@dataclass
class LocalExplanation:
    risk_score: float
    decision: str
    top_factors: list[ExplanationFactor]


def explain_customer(customer: dict, registry: ModelRegistry) -> LocalExplanation:
    features = build_model_features(customer, model_columns=registry.model_columns)
    risk_score = float(registry.model.predict_proba(features)[0][1])
    decision = registry.decide(risk_score)

    feature_importances = registry.model.feature_importances_
    values = features.iloc[0]

    impacts = [
        (column, feature_importances[i] * values[column])
        for i, column in enumerate(registry.model_columns)
    ]
    impacts.sort(key=lambda pair: pair[1], reverse=True)

    top_factors: list[ExplanationFactor] = []
    for feature_key, impact_score in impacts:
        description = FEATURE_TRANSLATIONS.get(feature_key)
        if description is None:
            continue
        top_factors.append(
            ExplanationFactor(feature_key=feature_key, description=description, impact_score=float(impact_score))
        )
        if len(top_factors) >= TOP_FACTORS_COUNT:
            break

    return LocalExplanation(risk_score=risk_score, decision=decision, top_factors=top_factors)


def print_transparency_report(customer: dict, registry: ModelRegistry) -> None:
    """CLI-friendly rendering of ``explain_customer``, mirroring the
    original script's printed transparency report."""
    result = explain_customer(customer, registry)
    print("====================================================")
    print("      RELATÓRIO DE TRANSPARÊNCIA DE CRÉDITO         ")
    print("====================================================")
    print(f"Probabilidade de Risco Calculada: {result.risk_score:.2%}")
    status = "NEGADO" if result.decision == "denied" else "APROVADO"
    print(f"Status Final: {status}")
    print("\n--- Motivos Principais da Decisão ---")
    for i, factor in enumerate(result.top_factors, start=1):
        print(f"{i}. {factor.description}")
    print("\n----------------------------------------------------")
    print("Nota de Conformidade (LGPD):")
    print("Esta análise foi realizada por um modelo estatístico automatizado")
    print("que avalia padrões de risco baseados em seu histórico financeiro.")
    print("Você tem o direito de solicitar uma revisão humana desta decisão.")
    print(f"(Régua de decisão: {DECISION_THRESHOLD:.0%})")
    print("====================================================")


if __name__ == "__main__":
    example_customer = {
        "age": 25,
        "monthly_income": 2500.0,
        "employment_months": 6,
        "dependents": 3,
        "bureau_score": 350,
        "negative_records_count": 2,
        "total_negative_amount": 1500.0,
        "cpf_inquiries_90d": 5,
        "worst_delinquency_days": 45,
        "internal_debt_balance": 1200.0,
        "relationship_days": 100,
        "requested_amount": 5000.0,
        "term_months": 12,
        "spending_90d": 1500.0,
        "income_90d": 2500.0,
        "transactions_90d": 10,
        "spending_30d": 800.0,
        "credit_limit_total": 2000.0,
        "account_balance_total": 9130.54,
        "marital_status": "single",
        "education_level": "high_school",
    }
    print_transparency_report(example_customer, ModelRegistry.load())
