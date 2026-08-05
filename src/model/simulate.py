"""CLI credit-approval simulator.

Thin port of ``simular_credito.py``. All feature math now goes through
``src.features.engineering.build_model_features`` instead of being
recomputed inline -- this is exactly the fix for the training/serving
skew bug the original script had (it used a spending-trend formula that
diverged from the one used at training time, and silently defaulted two
required fields to zero). See ``src/features/engineering.py`` for details.
"""

from __future__ import annotations

from src.model.registry import ModelRegistry

EXAMPLE_CUSTOMER: dict = {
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


def simulate_customer(customer: dict, registry: ModelRegistry | None = None) -> None:
    if registry is None:
        try:
            registry = ModelRegistry.load()
        except FileNotFoundError:
            print("Error: model not found. Run 'python -m src.model.train' first.")
            return

    risk_score = registry.predict_risk(customer)
    decision = registry.decide(risk_score)

    print("--- Credit Approval Simulator ---")
    print(f"Default probability: {risk_score:.2%}")
    if decision == "denied":
        risk_label = "Critical risk" if risk_score > 0.5 else "Moderate/high risk (above the 15% line)"
        print(f"DECISION: CREDIT DENIED ({risk_label})")
    else:
        print("DECISION: CREDIT APPROVED (low risk, within accepted limits)")
    print("\nTip: edit EXAMPLE_CUSTOMER in src/model/simulate.py to try other profiles.")


if __name__ == "__main__":
    simulate_customer(EXAMPLE_CUSTOMER)
