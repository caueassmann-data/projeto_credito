"""Database engine selection: local SQLite by default, Azure SQL opt-in.

Historically this project only worked against an Azure SQL database with
credentials hardcoded as placeholders in the source -- nobody outside the
original author could clone the repo and actually run the pipeline. This
module makes SQLite the default backend (zero setup, ships inside the
repo/container) while keeping the original Azure SQL path available for
anyone who wants to point the pipeline at a real cloud database.

The backend is selected via the ``DB_BACKEND`` environment variable
(``sqlite`` by default, or ``azure``). ``pyodbc`` -- which requires a
native ODBC driver to be installed on the host, historically the #1
reproducibility blocker for this project -- is only imported lazily
inside the Azure branch, so the default SQLite path never needs it.
"""

from __future__ import annotations

import os
import urllib.parse

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from src.paths import SQLITE_DB_PATH


def _get_sqlite_engine() -> Engine:
    return create_engine(f"sqlite:///{SQLITE_DB_PATH}")


def _get_azure_engine() -> Engine:
    # Imported lazily: only needed when DB_BACKEND=azure, so the default
    # SQLite path works even on machines without an ODBC driver installed.
    import pyodbc  # noqa: F401  (import only used to fail fast with a clear error)

    server = os.environ["AZURE_SQL_SERVER"]
    database = os.environ["AZURE_SQL_DATABASE"]
    username = os.environ["AZURE_SQL_USERNAME"]
    password = os.environ["AZURE_SQL_PASSWORD"]
    driver = os.environ.get("AZURE_SQL_DRIVER", "{ODBC Driver 18 for SQL Server}")

    connection_str = (
        f"DRIVER={driver};SERVER={server};DATABASE={database};"
        f"UID={username};PWD={password};Encrypt=yes;TrustServerCertificate=yes;"
    )
    params = urllib.parse.quote_plus(connection_str)
    return create_engine(f"mssql+pyodbc:///?odbc_connect={params}", fast_executemany=True)


def get_engine() -> Engine:
    """Return a SQLAlchemy engine for the configured DB_BACKEND.

    Defaults to a local SQLite file under ``data/credito.db`` so the
    project runs out of the box with no external service or credentials.
    Set ``DB_BACKEND=azure`` (plus ``AZURE_SQL_*`` env vars) to use the
    original Azure SQL path instead.
    """
    backend = os.environ.get("DB_BACKEND", "sqlite")
    if backend == "sqlite":
        return _get_sqlite_engine()
    if backend == "azure":
        return _get_azure_engine()
    raise ValueError(f"Unknown DB_BACKEND: {backend!r}. Expected 'sqlite' or 'azure'.")
