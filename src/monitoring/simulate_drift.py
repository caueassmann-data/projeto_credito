"""Synthetic drift simulation for the deployed credit-risk model.

Generates successive synthetic "batches" of loan applicants -- as if new
production traffic were arriving over time -- scores each batch with the
deployed model (via the same ``src.features.engineering.build_model_features``
path the API uses), and records summary metrics (mean risk score,
approval/denial rate) to a SQLite table so ``src/monitoring/dashboard.py``
can plot how the model's behaviour shifts as the population changes.

Each batch is also run through ``src.monitoring.drift_detection`` against
a same-generator, no-drift reference batch -- a statistically grounded
signal (Evidently's per-feature K-S/chi-squared tests), not just a
mean-score trend -- and ``should_recommend_retrain`` is checked after the
run so a real retraining policy has something concrete to act on. See
``run_simulation``'s docstring for why the reference is a synthetic
baseline rather than the training CSV directly.

Reuses ``src.data.generate.generate_customers`` for realistic demographic
data, then synthesizes the remaining English-named fields the model
needs directly -- a full relational accounts/transactions dataset isn't
needed just to demonstrate drift, and would make this script far slower
than a monitoring smoke test needs to be.

Run with:

    python -m src.monitoring.simulate_drift --batches 6 --drift-strength 1.0
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import UTC, datetime, timedelta

import pandas as pd
from sqlalchemy import text

from src.data.db import get_engine
from src.data.generate import generate_customers
from src.features.engineering import EDUCATION_MAP, MARITAL_STATUS_MAP
from src.model.registry import ModelRegistry
from src.monitoring.drift_detection import (
    DRIFT_REPORTS_TABLE,
    batch_to_dataframe,
    detect_drift,
    persist_drift_result,
    should_recommend_retrain,
)
from src.paths import BASELINE_METRICS_JSON

PT_TO_EN_MARITAL = {v: k for k, v in MARITAL_STATUS_MAP.items()}
PT_TO_EN_EDUCATION = {v: k for k, v in EDUCATION_MAP.items()}

INFERENCE_BATCHES_TABLE = "inference_batches"

# Metrics documented in README.md for the currently shipped model
# (models/*.pkl). Not recomputed here -- this refactor deliberately does
# not retrain the model (see README "Roadmap"), so the baseline for drift
# comparison is the documented figures from that original training run.
BASELINE_METRICS = {
    "roc_auc": 0.95,
    "recall_defaulters": 0.75,
    "accuracy": 0.96,
    "decision_threshold": 0.15,
    "source": "README-documented metrics from the original training run; not recomputed by this refactor.",
}


def _clipped_gauss(rng: random.Random, mean: float, std: float, lo: float, hi: float) -> float:
    """A Gaussian draw clipped to ``[lo, hi]``.

    Aggregate fields (sums/counts of many underlying transactions, like
    ``total_gastos_90d`` or ``qtd_transacoes_90d``) tend toward a
    roughly-normal shape by the Central Limit Theorem, not a uniform one.
    A plain ``rng.uniform(lo, hi)`` can match the reference's mean and
    still fail a Kolmogorov-Smirnov test because the *shape* is wrong --
    this is what actually made a supposedly drift_strength=0 ("no drift")
    batch look statistically different from the training-data reference.
    """
    return max(lo, min(hi, rng.gauss(mean, std)))


def generate_batch(n: int, seed: int, drift_strength: float = 0.0) -> list[dict]:
    """Generate ``n`` synthetic customers, ready for ``build_model_features``.

    ``drift_strength`` (0.0 = no drift, matching a "normal" population)
    gradually lowers the bureau score and raises debt/spending figures to
    simulate a riskier population arriving over time. Baseline (non-
    drifting) fields are drawn from Gaussians parameterized on the actual
    mean/std observed in ``data/dataset_credito_consolidado.csv`` -- see
    ``_clipped_gauss`` -- so a drift_strength=0 batch genuinely reads as
    "no drift" against that reference population, and only later batches
    diverge.
    """
    rng = random.Random(seed)
    customers = generate_customers(num_customers=n, seed=seed)

    batch = []
    for _, row in customers.iterrows():
        bureau_score = max(200, min(1000, int(rng.randint(200, 1000) - drift_strength * 250)))
        credit_limit_total = _clipped_gauss(rng, mean=2623, std=2389, lo=0, hi=10000)
        spending_90d = round(
            _clipped_gauss(rng, mean=23828, std=12842, lo=0, hi=72596) * (1 + drift_strength * 0.8), 2
        )
        spending_30d = round(spending_90d / 3 * rng.uniform(0.5, 1.5), 2)

        batch.append(
            {
                "age": int(row["idade"]),
                "monthly_income": float(row["renda_mensal_declarada"]),
                "employment_months": int(row["tempo_emprego_atual_meses"]),
                "dependents": int(row["quantidade_dependentes"]),
                "bureau_score": bureau_score,
                "negative_records_count": rng.randint(0, 5),
                "total_negative_amount": round(rng.uniform(0, 10000), 2) if rng.random() > 0.8 else 0.0,
                "cpf_inquiries_90d": rng.randint(0, 10),
                "worst_delinquency_days": round(
                    _clipped_gauss(rng, mean=41.7, std=39.7, lo=0, hi=120) * (1 + drift_strength * 0.5)
                ),
                "internal_debt_balance": round(
                    _clipped_gauss(rng, mean=3577, std=3339, lo=0, hi=9995) * (1 + drift_strength * 1.0), 2
                ),
                "relationship_days": round(_clipped_gauss(rng, mean=2146, std=1018, lo=5, hi=3652)),
                "requested_amount": round(rng.uniform(1000, 20000), 2),
                "term_months": rng.choice([6, 12, 18, 24]),
                "spending_90d": spending_90d,
                "income_90d": round(_clipped_gauss(rng, mean=24341, std=12812, lo=0, hi=73902), 2),
                "transactions_90d": round(_clipped_gauss(rng, mean=19.2, std=8.6, lo=5, hi=40)),
                "spending_30d": spending_30d,
                "credit_limit_total": credit_limit_total,
                "account_balance_total": round(_clipped_gauss(rng, mean=37591, std=21308, lo=116, hi=97191), 2),
                "marital_status": PT_TO_EN_MARITAL[row["estado_civil"]],
                "education_level": PT_TO_EN_EDUCATION[row["nivel_escolaridade"]],
            }
        )
    return batch


def _write_baseline_metrics() -> None:
    BASELINE_METRICS_JSON.write_text(json.dumps(BASELINE_METRICS, indent=2), encoding="utf-8")


def run_simulation(
    num_batches: int = 6,
    batch_size: int = 300,
    max_drift_strength: float = 1.0,
    base_seed: int = 1000,
    registry: ModelRegistry | None = None,
    reset: bool = True,
) -> pd.DataFrame:
    """Generate, score, and persist ``num_batches`` synthetic batches.

    Drift ramps linearly from 0 (batch 0) to ``max_drift_strength``
    (the final batch), simulating a gradually riskier population. Each
    batch is checked for statistical data drift (see
    ``src.monitoring.drift_detection``) against a same-generator,
    drift_strength=0 reference batch -- not directly against
    ``data/dataset_credito_consolidado.csv``.

    That's a deliberate choice, not an oversight: this simulator's
    transaction/account fields are drawn from simplified per-customer
    distributions, not the real pipeline's relational
    sum-of-many-transactions aggregation, so their exact *shape* doesn't
    perfectly match the training CSV even at zero intended drift --
    comparing against it directly made every batch look drifted,
    including "no drift" ones, which defeats the point of the demo.
    Comparing against a same-generator baseline isolates the signal this
    module actually controls (``drift_strength``) from that
    generator/pipeline mismatch. ``src.monitoring.drift_detection.load_reference_data``
    (the real training distribution) is still there and correct to use
    directly once real production traffic -- logged via
    ``src.audit.logger`` -- is available to compare against instead of a
    synthetic batch.
    """
    if registry is None:
        registry = ModelRegistry.load()

    engine = get_engine()
    if reset:
        with engine.begin() as conn:
            conn.execute(text(f"DROP TABLE IF EXISTS {DRIFT_REPORTS_TABLE}"))

    reference_batch = generate_batch(n=max(batch_size, 1000), seed=base_seed - 1, drift_strength=0.0)
    reference = batch_to_dataframe(reference_batch)
    start_time = datetime.now(UTC)
    rows = []
    for i in range(num_batches):
        drift_strength = max_drift_strength * (i / max(num_batches - 1, 1))
        batch = generate_batch(n=batch_size, seed=base_seed + i, drift_strength=drift_strength)
        risk_scores = [registry.predict_risk(customer) for customer in batch]
        decisions = [registry.decide(score) for score in risk_scores]

        drift_result = detect_drift(batch_to_dataframe(batch), reference=reference)
        persist_drift_result(batch_id=i, result=drift_result, engine=engine)

        approval_rate = decisions.count("approved") / len(decisions)
        rows.append(
            {
                "batch_id": i,
                "timestamp": (start_time + timedelta(days=7 * i)).isoformat(),
                "drift_strength": drift_strength,
                "batch_size": len(batch),
                "mean_risk_score": sum(risk_scores) / len(risk_scores),
                "approval_rate": approval_rate,
                "denial_rate": 1 - approval_rate,
                "dataset_drift_detected": drift_result.dataset_drift_detected,
                "drift_share": drift_result.drift_share,
            }
        )

    df = pd.DataFrame(rows)
    df.to_sql(INFERENCE_BATCHES_TABLE, engine, if_exists="replace", index=False)
    _write_baseline_metrics()
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate production drift against the deployed model.")
    parser.add_argument("--batches", type=int, default=6, help="Number of synthetic batches to generate.")
    parser.add_argument("--batch-size", type=int, default=300, help="Customers per batch.")
    parser.add_argument(
        "--drift-strength", type=float, default=1.0, help="Drift reached by the final batch (0 = no drift)."
    )
    args = parser.parse_args()

    df = run_simulation(
        num_batches=args.batches, batch_size=args.batch_size, max_drift_strength=args.drift_strength
    )
    print(f"Simulated {len(df)} batches. Wrote '{INFERENCE_BATCHES_TABLE}' and '{DRIFT_REPORTS_TABLE}' tables.")
    print(df[["batch_id", "drift_strength", "mean_risk_score", "approval_rate", "dataset_drift_detected"]])

    if should_recommend_retrain():
        print("\n*** RETRAIN RECOMMENDED: dataset drift detected in the last 2 consecutive batches. ***")
    else:
        print("\nNo retrain recommended: drift not detected in 2 consecutive recent batches.")


if __name__ == "__main__":
    main()
