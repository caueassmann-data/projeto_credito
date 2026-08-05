"""Streamlit drift-monitoring dashboard.

Reads the ``inference_batches`` table (written by
``src/monitoring/simulate_drift.py``) and the baseline training metrics
(``data/monitoring/baseline_metrics.json``) and renders three views: the
risk-score drift signal over time, the approval/denial rate trend, and a
comparison of the latest batch against the original training-time
metrics.

Run with:

    streamlit run src/monitoring/dashboard.py
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.data.db import get_engine
from src.monitoring.simulate_drift import INFERENCE_BATCHES_TABLE
from src.paths import BASELINE_METRICS_JSON

st.set_page_config(page_title="Credit Risk Model Monitoring", layout="wide")
st.title("📉 Credit Risk Model — Drift Monitoring")
st.caption(
    "Synthetic batches simulate new production traffic arriving over time. "
    "Run `python -m src.monitoring.simulate_drift` to (re)generate this data."
)


@st.cache_data(ttl=30)
def load_batches() -> pd.DataFrame:
    engine = get_engine()
    try:
        df = pd.read_sql(f"SELECT * FROM {INFERENCE_BATCHES_TABLE}", engine)
    except Exception:
        return pd.DataFrame()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("batch_id")


def load_baseline() -> dict | None:
    if not BASELINE_METRICS_JSON.exists():
        return None
    return json.loads(BASELINE_METRICS_JSON.read_text(encoding="utf-8"))


batches = load_batches()
baseline = load_baseline()

if batches.empty:
    st.warning(
        "No inference batches found yet. Run "
        "`python -m src.monitoring.simulate_drift --batches 6` first, then reload this page."
    )
    st.stop()

col1, col2, col3 = st.columns(3)
latest = batches.iloc[-1]
col1.metric("Latest mean risk score", f"{latest['mean_risk_score']:.1%}")
col2.metric("Latest approval rate", f"{latest['approval_rate']:.1%}")
col3.metric("Latest drift strength", f"{latest['drift_strength']:.2f}")

st.subheader("Risk score drift over time")
st.line_chart(batches.set_index("timestamp")[["mean_risk_score"]])

st.subheader("Approval vs. denial rate over time")
st.line_chart(batches.set_index("timestamp")[["approval_rate", "denial_rate"]])

st.subheader("Latest batch vs. original training-time baseline")
if baseline:
    baseline_col, latest_col = st.columns(2)
    with baseline_col:
        st.markdown("**Baseline (training run)**")
        st.write(
            {
                "ROC-AUC": baseline["roc_auc"],
                "Recall (defaulters)": baseline["recall_defaulters"],
                "Accuracy": baseline["accuracy"],
                "Decision threshold": baseline["decision_threshold"],
            }
        )
    with latest_col:
        st.markdown("**Latest synthetic batch**")
        st.write(
            {
                "Mean risk score": round(float(latest["mean_risk_score"]), 4),
                "Approval rate": round(float(latest["approval_rate"]), 4),
                "Denial rate": round(float(latest["denial_rate"]), 4),
                "Drift strength": round(float(latest["drift_strength"]), 4),
            }
        )
    st.caption(baseline["source"])
else:
    st.info("No baseline metrics file found yet -- run the drift simulator first.")

st.subheader("Raw batch data")
st.dataframe(batches, use_container_width=True)
