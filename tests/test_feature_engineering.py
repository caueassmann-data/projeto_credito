from __future__ import annotations

import pytest

from src.features.engineering import (
    build_model_features,
    compute_credit_utilization,
    compute_income_commitment,
    compute_spending_trend,
    load_model_columns,
)


class TestSpendingTrend:
    def test_matches_training_formula_not_the_simulator_bug(self):
        # The old simular_credito.py computed 30/((90/3)+1) = 30/31 = 0.9677...
        # That was the training/serving skew bug. The correct value, matching
        # extract_features.py's SQL (what actually trained the model), is
        # 30 / (90/3) = 1.0.
        result = compute_spending_trend(spending_30d=30, spending_90d=90)
        assert result == pytest.approx(1.0)
        assert result != pytest.approx(30 / ((90 / 3.0) + 1))

    def test_zero_90d_average_falls_back_to_one(self):
        assert compute_spending_trend(spending_30d=500, spending_90d=0) == 1.0

    def test_above_average_recent_spending(self):
        # Spending 900 in the last 30d vs. a 90d monthly average of 300 -> 3x
        assert compute_spending_trend(spending_30d=900, spending_90d=900) == pytest.approx(3.0)


class TestOtherDerivedFeatures:
    def test_credit_utilization(self):
        assert compute_credit_utilization(internal_debt_balance=500, credit_limit_total=999) == pytest.approx(0.5)

    def test_income_commitment(self):
        # installment = (5000 * 1.05) / 12 = 437.5; commitment = 437.5 / 2501
        result = compute_income_commitment(requested_amount=5000, term_months=12, monthly_income=2500)
        assert result == pytest.approx(437.5 / 2501)


class TestBuildModelFeatures:
    def test_output_columns_match_trained_model_exactly(self, sample_customer_payload):
        model_columns = load_model_columns()
        df = build_model_features(sample_customer_payload)
        assert list(df.columns) == model_columns
        assert len(df) == 1

    def test_marital_status_one_hot_encoding(self, sample_customer_payload):
        payload = dict(sample_customer_payload, marital_status="widowed")
        df = build_model_features(payload)
        assert df.loc[0, "estado_civil_Viúvo"] == 1
        for other in ["estado_civil_Solteiro", "estado_civil_Casado", "estado_civil_Divorciado"]:
            assert df.loc[0, other] == 0

    def test_education_level_one_hot_encoding(self, sample_customer_payload):
        payload = dict(sample_customer_payload, education_level="postgraduate")
        df = build_model_features(payload)
        assert df.loc[0, "nivel_escolaridade_Pós-Graduação"] == 1
        for other in ["nivel_escolaridade_Fundamental", "nivel_escolaridade_Médio", "nivel_escolaridade_Superior"]:
            assert df.loc[0, other] == 0

    def test_missing_required_field_raises(self, sample_customer_payload):
        incomplete = dict(sample_customer_payload)
        del incomplete["transactions_90d"]
        with pytest.raises(KeyError):
            build_model_features(incomplete)

    def test_derived_features_present_and_consistent(self, sample_customer_payload):
        df = build_model_features(sample_customer_payload)
        expected_trend = compute_spending_trend(
            sample_customer_payload["spending_30d"], sample_customer_payload["spending_90d"]
        )
        assert df.loc[0, "tendencia_gastos_recente"] == pytest.approx(expected_trend)
