# 💳 End-to-End Credit Risk Modeling Project

[![CI](https://github.com/caueassmann-data/projeto_credito/actions/workflows/ci.yml/badge.svg)](https://github.com/caueassmann-data/projeto_credito/actions/workflows/ci.yml)

This project simulates a complete banking credit analysis pipeline, integrating cloud infrastructure, data engineering, machine learning, and regulatory compliance (LGPD/GDPR principles).

---

## 🚀 Project Architecture

The project was built using the following layers:
1.  **Database (SQLite by default, Azure SQL optional):** Relational storage with 6 tables simulating a banking ecosystem (Customers, Accounts, Transactions, Internal History, External Bureau, and Credit Applications). The original design targeted Azure SQL exclusively; it's now the opt-in backend (`DB_BACKEND=azure`), with a local SQLite file as the zero-setup default -- see the "Full-Stack Architecture" section below for how this fits into the API/LLM/monitoring layers added since.
2.  **Data Ingestion:** Generation of 2,000 realistic records using the `Faker` library in Python and optimized ingestion via `fast_executemany`.
3.  **Feature Engineering:** Data extraction and transformation via SQL and Pandas to create predictive variables.
4.  **Machine Learning:** Model comparison (XGBoost vs. Random Forest) with 5-fold cross-validation.
5.  **Explainability & Compliance:** A transparency system to justify credit denials to the customer.

---

## 🧠 Engineering Decisions & Strategic Pivots

During development, strategic decisions were made to elevate the project from a simple academic model to a market-ready solution:

### 1. Advanced Feature Engineering
Initially, we focused on static data. However, we realized that for the financial sector, **dynamic behavior** is more critical. We implemented:
*   **Spending Trend (30d vs 90d):** A ratio that identifies if a customer is spending above their recent average.
*   **Credit Utilization Rate:** A metric that evaluates how "stretched" a customer is relative to their total credit limits.

### 2. Model Showdown: XGBoost vs. Random Forest
We compared two of the best algorithms for tabular data:
*   **XGBoost:** Proved to be extremely fast and precise.
*   **Random Forest:** Presented a better **F1-Score** and a **70% Recall** (ability to detect defaulters) after business rule adjustments.
*   **Decision:** We opted for **Random Forest** as the official model for providing a better balance and security for a financial institution prioritizing loss prevention.

### 3. Business Rule Adjustment (15% Threshold)
Standard ML models use a 50% probability cutoff. In the real world of credit, a 44% risk is unacceptable.
*   **Pivot:** We adjusted the approval policy to a **15% risk limit**. This drastically increased model security, aligning it with Fintech and Retail Banking standards.

---

## 🗺️ Roadmap

This project is under active evolution, moving from a standalone modeling pipeline into a small but complete credit-risk platform. Progress so far:

- [x] **Phase 0 — Foundation:** `src/` package layout, `pytest` test suite, `requirements.txt`, reproducible local setup (no cloud credentials required to run).
- [x] **Phase 1 — Inference API:** FastAPI service (`/predict`, `/explain`, `/health`) with Pydantic-validated input and auto-generated Swagger docs.
- [x] **Phase 2 — Containerization:** multi-stage `Dockerfile` and `docker-compose.yml`.
- [x] **Phase 3 — CI/CD:** GitHub Actions workflow running tests, linting, and a Docker build on every push/PR.
- [x] **Phase 4 — LLM explainability:** `/explain-natural` endpoint that turns the technical risk factors into a natural-language explanation for the customer, grounded in a small retrieval-augmented knowledge base (LGPD + credit-policy snippets).
- [x] **Phase 5 — Monitoring:** synthetic drift simulation plus a Streamlit dashboard tracking risk-score drift and approval-rate trends over time.
- [ ] **Phase 6 — Public deploy:** not part of this iteration; the API/Dockerfile are deploy-ready, but provisioning a live cloud endpoint is left as a follow-up.
- [ ] **Phase 7 — Promotion:** the architecture diagram below is included, but the LinkedIn post series and CV updates are left as a follow-up, outside the scope of this repository.
- [x] **MLOps hardening:** an audit trail for LGPD-style "right to explanation" requests, MLflow experiment tracking + model registry, Evidently-based statistical drift detection with an automated retrain-recommendation policy, and a scheduled GitHub Actions check that opens an issue when retraining looks warranted. See "Audit Trail & MLOps" below.

**A note on the trained model:** the `models/*.pkl` files were produced by the original (pre-refactor) training run against a specific, unseeded synthetic population. This refactor intentionally reuses those artifacts as-is rather than retraining, so the metrics documented below (and the XGBoost-vs-RandomForest / 15%-threshold narrative) stay accurate. New code (`src/data/generate.py`) is seeded for reproducibility going forward, but regenerating the model is a deliberate, separate action (`python -m src.model.train`), not an automatic side effect of this refactor.

**A fix along the way:** the original CLI simulator computed one derived feature (recent spending trend) with a slightly different formula than the one used to build the training data, and silently defaulted two required fields to zero. Both are fixed by routing every caller — extraction, the CLI, the API, and the monitoring simulator — through a single canonical module, `src/features/engineering.py`.

---

## 🏗️ Full-Stack Architecture

```mermaid
flowchart LR
    subgraph Data["Data Layer"]
        direction TB
        DB[("SQLite (default)\nor Azure SQL")]
        GEN["src/data/generate.py"]
        EXT["src/data/extract.py"]
        CSV["data/dataset_credito_consolidado.csv"]
        GEN --> DB --> EXT --> CSV
    end

    subgraph ML["Modeling"]
        direction TB
        TRAIN["src/model/train.py"]
        PKL[("models/*.pkl\n(served by default)")]
        MLFLOW[("MLflow tracking +\nmodel registry (staging)")]
        CSV --> TRAIN --> PKL
        TRAIN --> MLFLOW
    end

    subgraph FEAT["Canonical Features"]
        ENG["src/features/engineering.py"]
    end

    subgraph API["Inference API (FastAPI)"]
        direction TB
        PREDICT["POST /predict"]
        EXPLAIN["POST /explain"]
        NATURAL["POST /explain-natural"]
        HEALTH["GET /health"]
        AUDIT["GET /audit/{request_id}"]
    end

    subgraph AUDITLOG["Audit Trail"]
        AUDITDB[("audit_log table\nrequest_id -> decision")]
    end

    subgraph LLM["LLM + RAG"]
        direction TB
        OPENAI["OpenAI (if OPENAI_API_KEY set)"]
        STUB["Deterministic offline stub"]
        RAG["TF-IDF retrieval over\nLGPD / policy knowledge base"]
    end

    subgraph MON["Monitoring (Streamlit)"]
        direction TB
        DRIFT["src/monitoring/simulate_drift.py"]
        EVID["Evidently drift detection\n+ retrain policy"]
        DASH["src/monitoring/dashboard.py"]
        DRIFT --> EVID --> DASH
    end

    PKL --> API
    MLFLOW -.MODEL_SOURCE=mlflow.-> API
    ENG --> API
    ENG --> EXT
    ENG --> DRIFT
    NATURAL --> LLM
    RAG --> OPENAI
    PREDICT --> AUDITDB
    EXPLAIN --> AUDITDB
    NATURAL --> AUDITDB
    AUDITDB --> AUDIT

    DOCKER["Dockerfile + docker-compose.yml"] -.packages.-> API
    DOCKER -.packages.-> MON
    CI["GitHub Actions CI\n(pytest + ruff + docker build)"] -.validates.-> API
    SCHED["drift-monitor.yml\n(manual trigger)"] -.checks & alerts.-> EVID
```

No cloud credentials or paid API key are required for any of this to run: the default backend is SQLite, and `/explain-natural` falls back to a deterministic offline stub whenever `OPENAI_API_KEY` is unset — which is also how the test suite and CI exercise it. Public cloud deployment (Phase 6) and the promotional follow-ups (Phase 7's LinkedIn/CV items) are intentionally left out of this iteration.

---

## 📄 Transparency Report (Explainability)
In compliance with **LGPD (Brazilian Data Protection Law)** principles, we developed an explainability module that translates the AI "black box" into clear reasons for the customer, such as:
1.  External credit bureau scoring.
2.  Late payment history.
3.  Debt-to-income ratio.

---

## 🛠️ How to Run the Pipeline

No cloud credentials are required by default: `pip install -r requirements.txt` gets you a working local pipeline against SQLite. Run each step from the repo root:

1.  **`python -m src.data.generate`**: Creates synthetic banking data. Writes to a local SQLite database (`data/credito.db`) by default; set `DB_BACKEND=azure` (plus `AZURE_SQL_*` env vars) to target Azure SQL instead.
2.  **`python -m src.data.extract`**: Pulls data from the configured DB backend and creates the consolidated dataset with advanced features (`data/dataset_credito_consolidado.csv`).
3.  **`python -m src.reports.eda`**: Generates exploratory analysis plots to understand risk patterns (`reports/figures/`).
4.  **`python -m src.model.train`**: Handles training, model comparison, and saves the best model to `models/`. *(Not run automatically — see the Roadmap note above on why the shipped `models/*.pkl` files aren't regenerated by this refactor.)*
5.  **`python -m src.model.simulate`**: CLI to test approval for a hypothetical customer.
6.  **`python -m src.explain.local_explainer`**: Generates the transparency report for the customer.

A fully worked example lives in `tests/conftest.py`'s `sample_customer_payload` fixture, which mirrors the field names the API and CLI both expect.

---

## 🌐 Running the API

```bash
uvicorn src.api.main:app --reload
```

Then open `http://localhost:8000/docs` for interactive Swagger docs, or:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "age": 25, "monthly_income": 2500.0, "employment_months": 6, "dependents": 3,
  "bureau_score": 350, "negative_records_count": 2, "total_negative_amount": 1500.0,
  "cpf_inquiries_90d": 5, "worst_delinquency_days": 45, "internal_debt_balance": 1200.0,
  "relationship_days": 100, "requested_amount": 5000.0, "term_months": 12,
  "spending_90d": 1500.0, "income_90d": 2500.0, "transactions_90d": 10,
  "spending_30d": 800.0, "credit_limit_total": 2000.0, "account_balance_total": 9130.54,
  "marital_status": "single", "education_level": "high_school"
}'
```

`POST /explain-natural` uses the same payload and returns a natural-language explanation. Set `OPENAI_API_KEY` in a `.env` file (see `.env.example`) to use a real LLM call with retrieval-augmented context; leave it unset to get the deterministic offline stub.

**Auth:** `/predict`, `/explain`, `/explain-natural`, and `/audit` are open by default (fine for local dev). Set `API_KEY` in `.env` before deploying anywhere reachable from outside your machine -- every request then needs a matching `X-API-Key` header, or it gets a 401. `/health` is always open, for load-balancer probes.

## 🐳 Running with Docker

```bash
docker compose up --build
```

This starts the API on `http://localhost:8000` and the monitoring dashboard on `http://localhost:8501`. Or run just the API image directly:

```bash
docker build -t projeto-credito-api .
docker run -p 8000:8000 projeto-credito-api
```

## ✅ CI/CD

Every push and pull request runs `.github/workflows/ci.yml`: `ruff` linting, the full `pytest` suite (against SQLite, with `OPENAI_API_KEY` unset so no secret is required), and a Docker build.

## 📉 Monitoring Dashboard

```bash
python -m src.monitoring.simulate_drift --batches 6
streamlit run src/monitoring/dashboard.py
```

The first command generates synthetic "production batches" with gradually increasing risk (simulated drift) and scores them with the deployed model; the second opens a dashboard tracking risk-score drift, approval-rate trends, and a comparison against the original training-time metrics.

## 🔐 Audit Trail & MLOps

Three things a credit-scoring system needs beyond "the model works": a way to answer *why* a specific decision was made after the fact, a way to know *which* model version made it, and a way to notice when the model stops fitting reality.

**Audit trail (LGPD Art. 20 "right to explanation").** Every `/predict`, `/explain`, and `/explain-natural` call is logged -- inputs, score, decision, technical factors, and (for the natural-language endpoint) the exact text shown to the customer -- and returns a `request_id`. `GET /audit/{request_id}` replays that record later:

```bash
curl http://localhost:8000/audit/<request_id-from-a-previous-response>
```

This is the concrete mechanism behind "the customer can request a human review": without it, the API would answer once and forget.

**MLflow (experiment tracking + model registry).** `python -m src.model.train` now logs params/metrics for every candidate model to a local MLflow store (`data/mlflow.db` + `data/mlartifacts/`) and registers the winner under the `"staging"` alias -- it does **not** overwrite the shipped `models/*.pkl` the API serves by default. Inspect runs with:

```bash
mlflow ui --backend-store-uri sqlite:///data/mlflow.db
```

To actually serve a newly trained candidate instead of the shipped pickle, set `MODEL_SOURCE=mlflow` before starting the API. MLflow was chosen over jumping straight to a managed platform because Azure ML's own tracking API *is* the MLflow tracking API -- pointing this at a managed Azure ML workspace later is a tracking-URI change, not a rewrite.

**Statistical drift detection (Evidently) + retrain policy.** `src/monitoring/simulate_drift.py` now runs each synthetic batch through Evidently's per-feature Kolmogorov-Smirnov/chi-squared tests (not just a mean-score trend) and persists the result to a `drift_reports` table. `should_recommend_retrain()` flags a real signal -- dataset drift detected in 2+ consecutive batches, not a single noisy one -- and the dashboard surfaces it as a "retrain recommended" banner.

**Closing the loop.** `.github/workflows/drift-monitor.yml` (manual trigger -- Actions tab -> Drift Monitor -> Run workflow) simulates traffic, checks the retrain policy, and opens a GitHub issue automatically if retraining looks warranted, deduplicated against any already-open alert. It runs against synthetic traffic (no real production data exists for a portfolio project with no live deployment), but the same `should_recommend_retrain()` check is what a real deployment would point at production inference logs instead -- at which point restoring the commented-out weekly `schedule:` trigger in the workflow file would make sense.

---

## 📊 Final Model Results (Random Forest)
*   **ROC-AUC:** 0.95
*   **Recall (Defaulters):** 75%
*   **Global Accuracy:** 96%
*   **Decision Threshold:** 15% probability of default.

---
**Developed as a Case Study for Credit Risk & AI.**
