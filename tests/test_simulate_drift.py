from __future__ import annotations

import pandas as pd
from sqlalchemy import create_engine

import src.monitoring.simulate_drift as simulate_drift_module
from src.monitoring.simulate_drift import generate_batch, run_simulation


def test_generate_batch_is_deterministic_for_a_fixed_seed():
    batch_a = generate_batch(n=10, seed=42)
    batch_b = generate_batch(n=10, seed=42)
    assert batch_a == batch_b


def test_generate_batch_has_expected_shape_and_fields():
    batch = generate_batch(n=10, seed=42)
    assert len(batch) == 10
    expected_keys = {
        "age", "monthly_income", "employment_months", "dependents", "bureau_score",
        "negative_records_count", "total_negative_amount", "cpf_inquiries_90d",
        "worst_delinquency_days", "internal_debt_balance", "relationship_days",
        "requested_amount", "term_months", "spending_90d", "income_90d",
        "transactions_90d", "spending_30d", "credit_limit_total",
        "account_balance_total", "marital_status", "education_level",
    }
    assert set(batch[0].keys()) == expected_keys


def test_drift_strength_lowers_average_bureau_score():
    no_drift = generate_batch(n=200, seed=7, drift_strength=0.0)
    with_drift = generate_batch(n=200, seed=7, drift_strength=1.0)
    avg_no_drift = sum(c["bureau_score"] for c in no_drift) / len(no_drift)
    avg_with_drift = sum(c["bureau_score"] for c in with_drift) / len(with_drift)
    assert avg_with_drift < avg_no_drift


def test_run_simulation_persists_batches_and_drift_reports(tmp_path, monkeypatch):
    # Isolated file-based SQLite so this never touches the real data/credito.db.
    test_engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setattr(simulate_drift_module, "get_engine", lambda: test_engine)

    df = run_simulation(num_batches=2, batch_size=20, max_drift_strength=1.0)

    assert len(df) == 2
    assert "dataset_drift_detected" in df.columns
    assert "drift_share" in df.columns

    inference_batches = pd.read_sql("SELECT * FROM inference_batches", test_engine)
    assert len(inference_batches) == 2

    drift_reports = pd.read_sql("SELECT * FROM drift_reports", test_engine)
    assert len(drift_reports) == 2
