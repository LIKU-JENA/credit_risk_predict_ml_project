# Credit Risk Prediction System

Machine learning system that estimates the probability of default (PD) for home equity loan applicants, using the HMEQ dataset. A Flask API turns each prediction into a credit score, risk band and decision, with SHAP-based explanations.

> **Note:** The `models/`, `services/`, `explainability/`, `monitoring/` and `ui/` source files and the dataset are not included in the current copy of this repository. Add them before running the project.

## Features

- XGBoost, voting ensemble and logistic regression training pipelines
- Server-side engineering of financial ratios and risk flags
- REST API for real-time scoring
- SHAP reason codes for individual predictions
- Prediction logging and drift reporting
- Exploratory data analysis (EDA) report
- MLflow experiment tracking

## Architecture

```text
HMEQ data (CSV / MySQL)
  -> Feature engineering (ratios and flags)
  -> Preprocessing (scaling and encoding)
  -> Model training (tree models, XGBoost, logistic regression)
  -> MLflow tracking
  -> Saved pipeline (joblib)
  -> Flask REST API
  -> PD -> credit score -> risk band -> decision
  -> SHAP explanations
```

## Project Structure

| File | Purpose |
|---|---|
| `main.py` | Trains through `models.train_ensemble` |
| `master_pipeline.py` | Trains the XGBoost model (others can be uncommented) |
| `logistic_pipeline.py` | Trains the logistic regression baseline |
| `app.py` | API with prediction logging, drift and EDA endpoints |
| `app_nomonitoring.py` | API with prediction only |
| `eda_report.py` | Generates EDA plots and a statistical summary |
| `config.yaml` | Project settings, thresholds and paths |
| `testcases.txt` | Sample request payloads |
| `architecture.txt` | Pipeline diagram |
| `execution.txt` | Short run instructions |

## Getting Started

### Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install flask-cors matplotlib seaborn
```

For loading data from MySQL in `eda_report.py`, also install `sqlalchemy pymysql`.

### Data

Place the HMEQ dataset at `data/raw/hmeq.csv`. The target column is `BAD` (1 = default, 0 = repaid).

### Train

```bash
python master_pipeline.py       # XGBoost
python logistic_pipeline.py     # logistic regression baseline
python main.py                  # ensemble
```

The API loads the model from `artifacts/credit_risk_pipeline.pkl`.

### Run the API

```bash
python app.py                   # http://127.0.0.1:5002
python app_nomonitoring.py      # http://127.0.0.1:5000
```

### Generate the EDA report

```bash
python eda_report.py
```

Output is saved to `reports/exhaustive_eda_visuals.png` and `reports/exhaustive_eda_summary.txt`.

## API Reference

| Method | Endpoint | Description | Available in |
|---|---|---|---|
| GET | `/` | Web UI | both apps |
| POST | `/predict` | Score an applicant | both apps |
| GET | `/api/drift-report` | Drift analysis of logged predictions | `app.py` |
| GET | `/api/eda-report` | EDA plot as a base64 PNG | `app.py` |

### Example request

```bash
curl -X POST http://127.0.0.1:5002/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LOAN": 15000, "MORTDUE": 80000, "VALUE": 120000,
    "REASON": "HomeImp", "JOB": "Mgr", "YOJ": 5,
    "DEROG": 0, "DELINQ": 1, "CLAGE": 180,
    "NINQ": 2, "CLNO": 22, "DEBTINC": 34
  }'
```

The response contains these fields:

- `probability_of_default`
- `credit_score`
- `risk_band`
- `decision`
- `action_code`
- `explanation`
- `theme_color`

### Engineered features

The API calculates these, so you don't need to send them.

| Feature | Definition |
|---|---|
| `COLLATERAL` | `VALUE - MORTDUE` |
| `L_P_RATIO` | `LOAN / VALUE` |
| `L_C_RATIO` | `LOAN / COLLATERAL` |
| `C_P_RATIO` | `COLLATERAL / VALUE` |
| `HIGH_DEBTINC_FLAG` | 1 if `DEBTINC > 45` |
| `HAS_DEROG` | 1 if `DEROG > 0` |

Ratios are set to 0 when the denominator is 0.

## Monitoring

`app.py` appends each request, its predicted probability and its decision to `logs/production_predictions.csv`. The drift report compares this log with `data/processed/training_reference.csv`.

## Author
Minaketan Jena 
