"""Statistical data-drift detection against the training-data reference.

The original Fase 5 dashboard only tracked a mean risk score per batch --
useful as a rough signal, but not something you could defend in an audit
or use to trigger a real retraining decision. This module compares a
production (or synthetic) batch's feature distributions against the
population the shipped model was actually trained on, using Evidently's
per-feature Kolmogorov-Smirnov test and a dataset-level drift-share
threshold, and persists the result so a retraining policy can act on a
run of consecutive drifted batches rather than a single noisy one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DriftedColumnsCount, ValueDrift
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.db import get_engine
from src.paths import DATASET_CSV, REPO_ROOT

DRIFT_REPORTS_TABLE = "drift_reports"
DRIFT_SHARE_THRESHOLD = 0.25  # dataset flagged as "drifted" once >=25% of features drift
DRIFT_HTML_DIR = REPO_ROOT / "reports" / "drift"

# Numeric feature columns compared for drift. Excludes IDs/target/one-hot
# categoricals -- those are either irrelevant to drift (IDs) or already
# effectively covered structurally (a shift in the underlying categorical
# mix would still show up via the numeric features correlated with it).
DRIFT_FEATURE_COLUMNS = [
    "idade",
    "renda_mensal_declarada",
    "tempo_emprego_atual_meses",
    "quantidade_dependentes",
    "score_bureau",
    "qtd_apontamentos_negativos",
    "valor_total_negativado",
    "consultas_cpf_ultimos_90d",
    "maior_atraso_historico",
    "saldo_devedor_interno",
    "dias_relacionamento",
    "valor_solicitado",
    "prazo_meses",
    "total_gastos_90d",
    "total_entradas_90d",
    "qtd_transacoes_90d",
    "total_gastos_30d",
    "tendencia_gastos_recente",
    "limite_total",
    "saldo_total_contas",
    "taxa_utilizacao_limite",
    "comprometimento_renda",
]

_CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {DRIFT_REPORTS_TABLE} (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id INTEGER,
    timestamp TEXT NOT NULL,
    dataset_drift_detected INTEGER NOT NULL,
    drift_share REAL NOT NULL,
    n_features_drifted INTEGER NOT NULL,
    n_features_checked INTEGER NOT NULL,
    drifted_features TEXT NOT NULL,
    html_report_path TEXT
)
"""


@dataclass
class DriftResult:
    dataset_drift_detected: bool
    drift_share: float
    n_features_drifted: int
    n_features_checked: int
    drifted_features: list[str]
    html_report_path: str | None = None


def load_reference_data() -> pd.DataFrame:
    """The population the shipped model was actually trained on."""
    df = pd.read_csv(DATASET_CSV)
    return df[DRIFT_FEATURE_COLUMNS]


def batch_to_dataframe(batch: list[dict]) -> pd.DataFrame:
    """Convert a list of English-keyed customer dicts (as produced by
    ``src.monitoring.simulate_drift.generate_batch``) into the same
    legacy-column space the reference dataset uses -- via the canonical
    feature module, so this stays in sync with the API/extraction path
    instead of hand-rolling a second mapping."""
    from src.features.engineering import build_model_features, load_model_columns

    model_columns = load_model_columns()
    rows = [build_model_features(customer, model_columns=model_columns) for customer in batch]
    combined = pd.concat(rows, ignore_index=True)
    return combined[DRIFT_FEATURE_COLUMNS]


def detect_drift(
    current_batch: pd.DataFrame,
    reference: pd.DataFrame | None = None,
    save_html: bool = False,
    html_filename: str | None = None,
) -> DriftResult:
    """Compare ``current_batch`` against ``reference`` (defaults to the
    training data) with an explicit per-feature statistical test: the
    Kolmogorov-Smirnov test (p-value) for continuous columns, a
    chi-squared test (p-value) for low-cardinality/near-categorical ones.

    Evidently's own "auto" method selection switches to distance-based
    tests (Wasserstein, Jensen-Shannon) once either sample exceeds ~1000
    rows -- those report a *distance*, where a larger value means more
    different, the opposite direction from a p-value. Mixing that with a
    single "value < threshold means drifted" check (the natural reading
    for a p-value) silently inverts the drift signal for exactly the
    columns Evidently reclassifies. Forcing ``method="ks"``/``"chisquare"``
    keeps every column on p-value semantics, so one interpretation rule
    is actually correct for all of them.
    """
    if reference is None:
        reference = load_reference_data()

    # Classify each column (numerical vs. categorical) from the reference
    # alone, then force *both* datasets to use that same typing via an
    # explicit DataDefinition. Letting each dataset infer its own column
    # types independently is the default, but a small current-batch
    # sample can make an inherently continuous column look categorical
    # by cardinality alone -- e.g. 20 rows of a wide numeric range
    # landing on a handful of values -- which then disagrees with the
    # reference's typing and makes a method like "ks" invalid for it.
    probe_dataset = Dataset.from_pandas(reference, data_definition=DataDefinition())
    column_type = probe_dataset.data_definition.get_column_type
    categorical_columns = [col for col in reference.columns if str(column_type(col)).endswith("Categorical")]
    numerical_columns = [col for col in reference.columns if col not in categorical_columns]

    shared_definition = DataDefinition(categorical_columns=categorical_columns, numerical_columns=numerical_columns)
    ref_dataset = Dataset.from_pandas(reference, data_definition=shared_definition)
    cur_dataset = Dataset.from_pandas(current_batch, data_definition=shared_definition)

    p_value_threshold = 0.05
    per_column_method = {
        col: ("chisquare" if col in categorical_columns else "ks") for col in reference.columns
    }
    metrics = [
        DriftedColumnsCount(
            drift_share=DRIFT_SHARE_THRESHOLD,
            num_method="ks",
            num_threshold=p_value_threshold,
            cat_method="chisquare",
            cat_threshold=p_value_threshold,
        ),
        *(ValueDrift(column=col, method=method) for col, method in per_column_method.items()),
    ]

    report = Report(metrics)
    run = report.run(reference_data=ref_dataset, current_data=cur_dataset)
    result_dict = run.dict()

    drift_share = 0.0
    n_drifted = 0
    n_checked = 0
    drifted_features: list[str] = []
    for metric in result_dict["metrics"]:
        name = metric["metric_name"]
        if name.startswith("DriftedColumnsCount"):
            drift_share = metric["value"]["share"]
            n_drifted = int(metric["value"]["count"])
        elif name.startswith("ValueDrift(column="):
            n_checked += 1
            column = metric["config"]["column"]
            p_value = metric["value"]
            if p_value < p_value_threshold:
                drifted_features.append(column)

    html_path = None
    if save_html:
        DRIFT_HTML_DIR.mkdir(parents=True, exist_ok=True)
        filename = html_filename or f"drift_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.html"
        html_path = str(DRIFT_HTML_DIR / filename)
        run.save_html(html_path)

    return DriftResult(
        dataset_drift_detected=drift_share >= DRIFT_SHARE_THRESHOLD,
        drift_share=drift_share,
        n_features_drifted=n_drifted,
        n_features_checked=n_checked,
        drifted_features=drifted_features,
        html_report_path=html_path,
    )


def persist_drift_result(batch_id: int, result: DriftResult, engine: Engine | None = None) -> None:
    if engine is None:
        engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text(_CREATE_TABLE_SQL))
        conn.execute(
            text(
                f"""
                INSERT INTO {DRIFT_REPORTS_TABLE}
                (batch_id, timestamp, dataset_drift_detected, drift_share,
                 n_features_drifted, n_features_checked, drifted_features, html_report_path)
                VALUES (:batch_id, :timestamp, :dataset_drift_detected, :drift_share,
                        :n_features_drifted, :n_features_checked, :drifted_features, :html_report_path)
                """
            ),
            {
                "batch_id": batch_id,
                "timestamp": datetime.now(UTC).isoformat(),
                "dataset_drift_detected": int(result.dataset_drift_detected),
                "drift_share": result.drift_share,
                "n_features_drifted": result.n_features_drifted,
                "n_features_checked": result.n_features_checked,
                "drifted_features": json.dumps(result.drifted_features),
                "html_report_path": result.html_report_path,
            },
        )


def should_recommend_retrain(engine: Engine | None = None, consecutive_batches: int = 2) -> bool:
    """Recommend retraining once dataset drift was detected in each of the
    last ``consecutive_batches`` recorded checks -- a single drifted batch
    can be noise; a run of them is a real signal."""
    if engine is None:
        engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text(_CREATE_TABLE_SQL))
        rows = conn.execute(
            text(f"SELECT dataset_drift_detected FROM {DRIFT_REPORTS_TABLE} ORDER BY id DESC LIMIT :n"),
            {"n": consecutive_batches},
        ).fetchall()

    if len(rows) < consecutive_batches:
        return False
    return all(row[0] == 1 for row in rows)
