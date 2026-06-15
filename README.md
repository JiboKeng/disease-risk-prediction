# Clinical Heart Disease Telemetry: End-to-End Automated MLOps Pipeline

An enterprise-grade, production-ready machine learning pipeline engineered to extract, clean, diagnose, and validate clinical cardiovascular telemetry data. 

This project shifts away from fragile, human-in-the-loop Jupyter notebooks toward an **Automated Data Quality Gateway** architecture. It implements runtime data contracts, automated statistical diagnosis, passive visualization logging, and automated class-imbalance defense mechanisms to guarantee that downstream machine learning models are never compromised by corrupt clinical data.

---

##  System Architecture & Workflow

1. **Ingestion Layer (`source/etl.py` & `source/database.py`)** -> Extracts raw clinical indicators from storage and loads them securely into a dedicated MySQL warehouse using connection pooling.
2. **Standardization Gating (`source/cleaning_and_more_preprocessing.py`)** -> Instantly intercepts missing value placeholders (e.g., `-9`) and maps anonymous alphanumeric column indexes to intuitive clinical names. Enforces strict schema data types.
3. **Automated Diagnostic Engine (`source/eda_engine.py`)** -> Diagnoses data distributions silently. Detects skewness, measures outliers, checks missingness thresholds, and writes dynamic imputation strategies directly back to configuration. Generates passive visualizations for MLOps dashboards.
4. **Data Validation Gate (`source/data_validation_gate.py`)** -> A strict "go/no-go" runtime checkpoint. Inspects the final preprocessed artifact against hard clinical boundaries, shape integrity, and target distribution balance before clearing it for the training phase.
5. **Orchestration Hub (`run_pipeline.py`)** -> The master controller executing and tracking the pipeline state end-to-end.
6. **High-Sensitivity Modeling (`source/train.py`)** -> Trains an XGBoost classifier optimized heavily for clinical sensitivity (**97% Recall**) to eliminate dangerous false negatives, logging performance metrics and parameters via MLflow.
7. **Production Serving (`source/app.py`)** -> Exposes the serialized model via a high-performance FastAPI REST API endpoint containerized via Docker.

---

## 📂 Project Directory Tree

```text
disease-risk-prediction/
├── artifacts/                  # Directory for pipeline artifacts (e.g., intermediate data, saved weights)
├── logs/                       # Directory for system and execution log files
├── mlartifacts/                # MLflow tracking directory
│   └── 1/
│       └── models/             # Logged and versioned MLflow models
├── source/                     # Core application source code
│   ├── __init__.py             # Makes source a Python package
│   ├── app.py                  # FastAPI REST API implementation
│   ├── cleaning_and_more_preprocessing.py # Data cleaning and transformation logic
│   ├── data_validation_gate.py # Data validation checks/gates before processing
│   ├── database.py             # MySQL database connection and session handling
│   ├── eda_engine.py           # Exploratory Data Analysis routines
│   ├── etl.py                  # Extract, Transform, Load pipeline script
│   ├── log.py                  # Custom logging configuration module
│   ├── playground_for_EDA_and_cleaning.ipynb # Jupyter notebook for experimentation
│   └── train.py                # Model training logic (XGBoost)
├── .dockerignore               # Files to exclude from the Docker build context
├── .gitignore                  # Files to exclude from Git version control
├── Dockerfile                  # Containerization blueprint for the application
├── README.md                   # Project documentation and setup instructions
├── config.yaml                 # Centralized configuration parameters (hyperparameters, paths, etc.)
├── docker-compose.yml          # Multi-container orchestration (App, Database, MLflow)
├── requirements.txt            # Python package dependencies
├── run_pipeline.py             # Main execution script to trigger the full pipeline
└── test_api.py                 # Integration/unit tests for the FastAPI endpoint
