# 💳 End-to-End Credit Risk Modeling Project

This project simulates a complete banking credit analysis pipeline, integrating cloud infrastructure, data engineering, machine learning, and regulatory compliance (LGPD/GDPR principles).

---

## 🚀 Project Architecture

The project was built using the following layers:
1.  **Database (Azure SQL):** Relational storage with 6 tables simulating a banking ecosystem (Customers, Accounts, Transactions, Internal History, External Bureau, and Credit Applications).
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

## 📄 Transparency Report (Explainability)
In compliance with **LGPD (Brazilian Data Protection Law)** principles, we developed an explainability module that translates the AI "black box" into clear reasons for the customer, such as:
1.  External credit bureau scoring.
2.  Late payment history.
3.  Debt-to-income ratio.

---

## 🛠️ How to Run the Pipeline

Follow the script order to replicate the project:

1.  **`generate_data.py`**: Creates synthetic data and uploads it to Azure.
2.  **`extract_features.py`**: Pulls data from the DB and creates the consolidated dataset with advanced features.
3.  **`eda_analise.py`**: Generates exploratory analysis plots to understand risk patterns.
4.  **`treinar_modelo.py`**: Handles training, model comparison, and saves the best `.pkl`.
5.  **`simular_credito.py`**: Interface to test approval for new hypothetical customers.
6.  **`explicar_decisao.py`**: Generates the transparency report for the customer.

---

## 📊 Final Model Results (Random Forest)
*   **ROC-AUC:** 0.95
*   **Recall (Defaulters):** 75%
*   **Global Accuracy:** 96%
*   **Decision Threshold:** 15% probability of default.

---
**Developed as a Case Study for Credit Risk & AI.**
