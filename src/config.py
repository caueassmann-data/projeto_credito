"""Application settings, loaded from environment variables and/or a
local ``.env`` file (see ``.env.example`` for the full list).

Centralizing settings here means secrets never need to be hardcoded in
source (as the original ``generate_data.py``/``extract_features.py`` did
with Azure placeholders) and every module reads configuration the same
way.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    db_backend: str = "sqlite"

    # Azure SQL (only required when db_backend="azure")
    azure_sql_server: str | None = None
    azure_sql_database: str | None = None
    azure_sql_username: str | None = None
    azure_sql_password: str | None = None
    azure_sql_driver: str = "{ODBC Driver 18 for SQL Server}"

    # LLM (Fase 4). When unset, src.llm.explain_llm falls back to a
    # deterministic offline stub -- no key is required to run the API,
    # the test suite, or CI.
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    # API key auth. When unset (the default -- local dev, tests, CI),
    # /predict, /explain, /explain-natural, and /audit are open. Setting
    # API_KEY (e.g. in a cloud deployment) requires every request to send
    # a matching X-API-Key header -- see src.api.dependencies.require_api_key.
    api_key: str | None = None


# Module-level default for general (non-security-sensitive) settings like
# DB_BACKEND. Code paths that decide behaviour based on OPENAI_API_KEY
# presence (src.llm.explain_llm) re-instantiate Settings() at call time
# instead of using this singleton, so tests can monkeypatch the
# environment variable and see the change take effect immediately --
# a module-level singleton built once at import time would not.
settings = Settings()
