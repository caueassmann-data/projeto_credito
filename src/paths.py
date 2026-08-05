"""Central path resolution for the project.

Every path is derived from this file's location, so scripts can be run
from any working directory (``python -m src.model.train`` from the repo
root, from within a Docker container, or from a test runner) without
relying on the caller's current working directory matching the repo root.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports" / "figures"
MONITORING_DIR = DATA_DIR / "monitoring"

DATASET_CSV = DATA_DIR / "dataset_credito_consolidado.csv"
MODEL_PKL = MODELS_DIR / "melhor_modelo_credito.pkl"
MODEL_COLUMNS_PKL = MODELS_DIR / "colunas_modelo.pkl"

SQLITE_DB_PATH = DATA_DIR / "credito.db"
BASELINE_METRICS_JSON = MONITORING_DIR / "baseline_metrics.json"

MLFLOW_DB_PATH = DATA_DIR / "mlflow.db"
MLFLOW_ARTIFACT_DIR = DATA_DIR / "mlartifacts"
MLFLOW_MODEL_NAME = "credit-risk-model"
MLFLOW_EXPERIMENT_NAME = "credit-risk-training"

for _dir in (DATA_DIR, MODELS_DIR, REPORTS_DIR, MONITORING_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
