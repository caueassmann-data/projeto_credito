from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from src.monitoring.drift_detection import (
    DRIFT_FEATURE_COLUMNS,
    DriftResult,
    detect_drift,
    persist_drift_result,
    should_recommend_retrain,
)


def _synthetic_frame(seed: int, shift: float = 0.0, n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({col: rng.normal(loc=shift, scale=1.0, size=n) for col in DRIFT_FEATURE_COLUMNS})


def _memory_engine():
    return create_engine("sqlite:///:memory:")


class TestDetectDrift:
    def test_identical_distributions_show_little_to_no_drift(self):
        reference = _synthetic_frame(seed=1)
        current = _synthetic_frame(seed=2)  # same distribution, different draw
        result = detect_drift(current, reference=reference)
        assert result.drift_share < 0.5
        assert result.dataset_drift_detected is False

    def test_strongly_shifted_distribution_is_flagged(self):
        reference = _synthetic_frame(seed=1)
        current = _synthetic_frame(seed=2, shift=8.0)  # every feature shifted hard
        result = detect_drift(current, reference=reference)
        assert result.drift_share >= 0.5
        assert result.dataset_drift_detected is True
        assert result.n_features_drifted >= len(DRIFT_FEATURE_COLUMNS) // 2
        assert set(result.drifted_features).issubset(set(DRIFT_FEATURE_COLUMNS))


class TestPersistence:
    def test_persist_and_retrain_policy_needs_consecutive_drift(self):
        engine = _memory_engine()

        drifted = DriftResult(
            dataset_drift_detected=True, drift_share=0.8, n_features_drifted=17,
            n_features_checked=21, drifted_features=["score_bureau"],
        )
        not_drifted = DriftResult(
            dataset_drift_detected=False, drift_share=0.1, n_features_drifted=2,
            n_features_checked=21, drifted_features=[],
        )

        # Only one drifted batch so far -> not enough history to recommend retrain.
        persist_drift_result(batch_id=0, result=drifted, engine=engine)
        assert should_recommend_retrain(engine=engine, consecutive_batches=2) is False

        # A non-drifted batch in between breaks the streak.
        persist_drift_result(batch_id=1, result=not_drifted, engine=engine)
        assert should_recommend_retrain(engine=engine, consecutive_batches=2) is False

        # Two drifted batches in a row -> retrain recommended.
        persist_drift_result(batch_id=2, result=drifted, engine=engine)
        persist_drift_result(batch_id=3, result=drifted, engine=engine)
        assert should_recommend_retrain(engine=engine, consecutive_batches=2) is True
