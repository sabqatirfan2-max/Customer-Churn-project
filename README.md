# Customer Churn Prediction & Analytics Pipeline

## Project area
**Data Science Engineering / Machine Learning Engineering**

## Overview
An end-to-end, reproducible machine-learning project that predicts whether a fictional subscription customer is likely to churn. It includes data validation, preprocessing, model training, evaluation, saved artifacts, and batch prediction.

This repository uses a **synthetic demonstration dataset** generated for this project. It does not contain real customer records, and its metrics must not be interpreted as evidence of real-world business performance.

## Problem statement
Subscription businesses lose revenue when customers discontinue service. The goal is to build a repeatable pipeline that uses customer tenure, charges, support activity, contract type, service type, and payment preferences to estimate churn risk.

## Engineering workflow
1. Validate the input schema and required fields.
2. Split data into training and test sets using a fixed random seed and stratification.
3. Preprocess numeric and categorical features using a scikit-learn `ColumnTransformer`.
4. Train a class-balanced Random Forest classifier inside a `Pipeline`.
5. Evaluate using accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and classification report.
6. Persist the complete preprocessing + model pipeline.
7. Load the artifact to score new customer records from a CSV file.

## Repository structure
```text
customer_churn_data_science_engineering/
├── data/customers.csv
├── src/
│   ├── generate_data.py
│   ├── train.py
│   └── predict.py
├── tests/test_pipeline.py
├── requirements.txt
└── README.md
```

## Run locally
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --data data/customers.csv --output models/churn_pipeline.joblib
python src/predict.py --input data/customers.csv --model models/churn_pipeline.joblib --output predictions.csv
```

The training script prints evaluation metrics and saves the trained pipeline. The prediction script writes a CSV containing customer IDs and predicted churn probabilities/classes.

## Regenerate the synthetic dataset
```bash
python src/generate_data.py --output data/customers.csv --rows 1200
```

## Testing
```bash
pytest -q
```

## Limitations and responsible use
- The data is synthetic and intentionally simplified.
- The model is a demonstration, not a production-ready retention decision system.
- Before real deployment, use consented and representative data, check data quality and leakage, assess performance across relevant customer groups, calibrate probabilities, monitor drift, and keep human review in the decision loop.
- Do not use predictions as the sole basis for denying service or making consequential decisions.

## Possible extensions
- Add an API using FastAPI.
- Track experiments and parameters with MLflow.
- Add data-drift monitoring and scheduled retraining.
- Package the workflow in Docker and run it in CI.
