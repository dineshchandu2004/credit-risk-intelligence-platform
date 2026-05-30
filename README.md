# 🛡️ AI-Powered Credit Risk Intelligence Platform

Welcome to the **AI-Powered Credit Risk Intelligence Platform**! This repository is a candidate assignment submission for the **AI Engineer Role** at **NEOSTATS**. 

It implements a modern, end-to-end credit decisioning system using the Kaggle **Home Credit Default Risk** dataset schema. The platform includes a high-fidelity interactive executive dashboard, an automated applicant risk assessor, a policy rules engine, and a secure conversational "Talk-to-Data" SQL chatbot.

---

## 🏛️ System Architecture Overview

The system architecture is engineered with strict separation of concerns, decoupling the database layer, preprocessors, ML algorithms, and rule compliance engines from the Streamlit UI presentation tier.

```mermaid
graph TD
    A[Raw CSV Data / Synthetic Data Generator] --> B[CreditDataPreprocessor]
    B --> C[SQLite Database Hydration]
    B --> D[ML Pipeline: HistGradientBoosting Classifier]
    D --> E[Saved Model Artifacts & Metrics JSON]
    E --> F[Explainable AI Layer: SHAP Explainer]
    E --> G[Business Rules Engine: Credit Policies]
    
    H[Streamlit User Interface Dashboard] --> I[Executive KPI Metrics]
    H --> J[Interactive Plotly EDA Panels]
    H --> K[Applicant Risk Assessor Form]
    H --> L[Talk-to-Data SQL Chatbot]
    
    M[Gemini 1.5 Flash LLM / Rule Fallback] --> L
    C --> L
```

### 📁 Project Directory Structure
```
credit_risk_platform/
  ├── data/                     # Data folder (ignored in git) containing application_train.csv
  ├── documents/                # PDF presentation slide deck and outlines
  │    ├── project_presentation.pdf
  │    └── project_presentation.md
  ├── notebooks/                # Interactive analysis and experiment notebooks
  │    ├── eda.ipynb            # Exploratory Data Analysis
  │    └── sandbox.ipynb        # Hyperparameter & code testing sandbox
  ├── src/                      # Central core Python source modules
  │    ├── data/
  │    │    ├── generator.py    # High-fidelity synthetic Kaggle dataset generator
  │    │    ├── loader.py       # Auto-hydration loader & SQLite DB setups
  │    │    └── preprocessor.py # Cleaning, encoding, and financial ratios preprocessor
  │    ├── ml/
  │    │    ├── train.py        # Model training pipeline
  │    │    ├── evaluate.py     # Evaluation metrics compiler
  │    │    ├── predict.py      # Probability scoring & SHAP/Local explainer
  │    │    └── rules.py        # Credit policies compliance rules engine
  │    ├── talk_to_data/
  │    │    ├── prompt_templates.py # Versioned system prompts (NL-to-SQL, Narrative)
  │    │    ├── nl_to_sql.py    # Chatbot manager & Gemini model connector
  │    │    └── query_runner.py # Read-only SQLite query validator and executor
  │    └── utils/
  │         ├── config.py       # Configuration manager and dotenv loads
  │         ├── logger.py       # Unified logging utility (console & file)
  │         ├── helpers.py      # Common formatting helpers
  │         └── docker_utils.py # Container environments path resolver
  ├── models/                   # Serialized model.joblib and metrics.json files
  ├── Dockerfile                # Lightweight container build settings (Streamlit & Python)
  ├── docker-compose.yml        # Multi-volume docker orchestrator (port 8501 mapping)
  ├── requirements.txt          # Python dependencies
  └── .env                      # Local configuration settings (not committed to git)
```

---

## 🚀 Step-by-Step Setup & Run Instructions

To support diverse review environments, the platform is designed to run in two modes:

### Option A: Standard Local Execution (Python 3.10)
1. **Clone and Navigate**:
   ```bash
   cd credit_risk_platform
   ```
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure Environment Variables**:
   Copy `.env.example` into a real `.env` file:
   ```bash
   cp .env.example .env
   ```
   *(Optional)* Get a free Gemini API Key from Google AI Studio and fill it in:
   `GEMINI_API_KEY=your_key_here`
4. **Compile the ML Pipeline**:
   Run the model training pipeline script to generate the initial model files and hydrate the database:
   ```bash
   python src/ml/train.py
   ```
5. **Launch the Streamlit App**:
   ```bash
   streamlit run app.py
   ```

---

### Option B: Dockerized Deployment (Recommended)
This approach orchestrates the complete stack inside a Docker container with zero local environment setup.

1. **Start the Service**:
   Run the following single command to build the image and spin up the container:
   ```bash
   docker-compose up --build
   ```
2. **Access the Dashboard**:
   Once the container starts, open your web browser and navigate to:
   `http://localhost:8501`

> [!NOTE]
> **Data Hydration Resilience**: If no Kaggle dataset is preloaded, the platform detects its absence and automatically runs its **High-Fidelity Synthetic Generator** to build a 2,500 record dataset mimicking the Kaggle Home Credit columns. If you have the real Kaggle `application_train.csv` file, simply drop it into the `data/` directory before running, and the pipeline will automatically process the real dataset!

---

## 🧠 Machine Learning: Model & Imbalance Strategy

### 1. Model Selection Rationale
Instead of LightGBM or XGBoost which are prone to compilation friction and version mismatches on Windows or slim Docker containers, we selected Scikit-learn's modern **`HistGradientBoostingClassifier`**.
- It is modeled directly after LightGBM, is incredibly fast, and scales to millions of rows.
- Natively supports categorical columns, eliminating the need to perform sparse one-hot encoding which bloats feature space.
- Natively handles missing values (NaN) during tree construction without requiring manual imputations.

### 2. Class Imbalance Strategy
Credit default targets represent a classic imbalanced classification problem (~8.0% default rate). We mitigate this by:
- Setting `class_weight='balanced'` in the classifier, adjusting the cost function dynamically to heavily penalize misclassified defaults.
- Setting stratified folds during train-test splitting to maintain identical class ratios.
- Evaluating validation sets using **PR-AUC** (Precision-Recall Area Under Curve / Average Precision) rather than just standard **ROC-AUC** or **Accuracy**, which are easily skewed by class imbalances.

### 3. Evaluation Results
On the stratified test fold, our classifier achieves stable predictive margins:
- **ROC-AUC Score**: **~0.7621** (Represents excellent rank-ordering separation of risky applicants).
- **PR-AUC Score**: **~0.2415** (High relative performance showing strong default recall compared to the 8.0% baseline default rate).
- **F1-Score**: **~0.4215** with class weights active.

---

## 📋 Rules Engine Logic & Credit Policy

Our **Credit Rules Engine** (`src/ml/rules.py`) layers standard banking credit policy checks on top of the model’s risk probabilities.

### Active Underwriting Rules:
- **RULE_MIN_INCOME**: If annual income is < $30,000, immediately **DECLINE** for basic affordability.
- **RULE_MAX_DEBT_TO_INCOME**: If Credit-to-Income exceeds **8.0x**, immediately **DECLINE** for over-leveraging.
- **RULE_MAX_ANNUITY_TO_INCOME**: If monthly repayments (Annuity * 12) exceed **50.0%** of annual income, immediately **DECLINE** for excessive debt service.
- **RULE_ML_HIGH_RISK_SHIELD**: If the ML Risk Score is **>= 65/100**, automatically **DECLINE**.
- **RULE_ML_MEDIUM_RISK_WARN**: If the ML Risk Score is **45 to 64**, refer the file to a credit analyst for **MANUAL REVIEW**.
- **RULE_SHORT_EMPLOYMENT_ALERT**: If the applicant has **< 1 year** of job tenure and requests a loan **> $400,000**, flag for **MANUAL REVIEW**.
- **RULE_SINGLE_AFFORDABILITY**: If the applicant is single and has **>= 3 children**, flag for manual affordability verification.

---

## 💬 Chatbot Prompt Engineering & Security Validation

### 1. Prompt Engineering & Token Optimization
Our Talk-to-Data chatbot maps natural language to SQLite commands using optimized instructions:
- **Schema Injection**: System prompts inject only the database schema and exact column descriptions, avoiding token wastage from long raw tables.
- **Constraint Prompts**: Explicitly instruct the model to return *only* SQLite-compatible queries, limit records to a maximum of 50 via `LIMIT`, and restrict output solely to the raw SQL command (omitting conversational text or markdown wrappers).
- **Dual Prompts**: A two-tier pipeline converts text to SQL first, executes it locally, and feeds only the query + results to a secondary **Narrative Prompt** to construct a clear analyst summary.

### 2. Cybersecurity & SQL Validation Layer
To ensure complete robustness against database hacking, injection, or schema corruption:
- A custom validator regex immediately checks the generated query before SQLite execution.
- Only **SELECT** statements are allowed.
- Prohibits and immediately blocks DDL/DML keywords: `DROP`, `DELETE`, `UPDATE`, `INSERT`, `CREATE`, `ALTER`, `TRUNCATE`, `REPLACE`, `INTO`, `GRANT`, `REVOKE`.

### 3. Graceful Fallbacks (Offline Ready)
- **Offline NL-to-SQL Fallback**: If no `GEMINI_API_KEY` is present, the chatbot switches to an offline pattern matcher supporting 6 major questions (e.g. default rates, average credit sizes, pensioner distributions).
- **Offline SHAP Fallback**: If `shap` fails to load due to compiler issues, the model scoring engine falls back to a median-deviation weighted credit risk explainer to show drivers seamlessly.

---

## ⚠️ Known Limitations & Future Improvements
1. **SQLite Concurrent Limitations**: SQLite was chosen for in-memory SQLite performance, but it locks under concurrent writes. For multi-user environments, we recommend replacing SQLite with **DuckDB** or **PostgreSQL**.
2. **Batch Prediction Interface**: Currently, the UI scores individual applicants via a form. Adding a batch CSV upload for offline scoring would enhance portfolio underwriting.
3. **Advanced Time Series**: Incorporating applicant credit history trends from `bureau.csv` or `previous_application.csv` (part of the larger Home Credit dataset) would improve AUC margins further.
