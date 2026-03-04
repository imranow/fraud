# Fraud Detection Pipeline

A production-quality ML pipeline for detecting fraudulent insurance claims.

## Architecture

- **Optuna** — Bayesian hyperparameter optimization (50 trials, 5-fold stratified CV)
- **MLflow** — Experiment tracking, metric logging, model registry
- **ZenML** — Pipeline orchestration with reproducible, modular steps
- **Evidently** — Data drift detection and model monitoring
- **KServe** — Scalable model serving on Kubernetes (Azure AKS)

## Project Structure

```
src/
├── config.py              # Central configuration
├── data/
│   ├── loader.py          # Data loading & validation
│   └── preprocessor.py    # Feature engineering & sklearn pipeline
├── models/
│   ├── trainer.py         # Optuna + MLflow training
│   └── predictor.py       # Production prediction interface
├── pipelines/
│   └── training_pipeline.py  # ZenML pipeline definition
└── utils/
    └── logger.py          # Logging setup
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
zenml init
```

## Training

Run the full training pipeline (data ingestion → preprocessing → Optuna optimization → evaluation):

```bash
python run_pipeline.py --data-path data/claims_data.csv
```

View experiment results:

```bash
mlflow ui
# Open http://localhost:5000
```

## Prediction

After training, predict fraud on a new claim:

```bash
python predict.py '{
  "claim_id": "CLM-99999",
  "claim_amount": 5000.0,
  "policy_age_days": 100,
  "num_previous_claims": 3,
  "claim_hour": 2,
  "days_to_report": 15,
  "has_police_report": 0,
  "has_witness": 0,
  "claim_type": "theft",
  "region": "London"
}'
```

Output:
```json
{
  "claim_id": "CLM-99999",
  "fraud_probability": 0.7832,
  "is_fraudulent": true
}
```

## Monitoring

Generate a data drift report comparing training data against new incoming data:

```bash
python monitoring/drift_report.py \
  --reference /path/to/training_data.csv \
  --current /path/to/new_data.csv \
  --output outputs/drift_report.html
```

## Tests

```bash
pytest tests/ -v
```

## Deployment

See `serving/kserve_config.yaml` for the KServe InferenceService manifest and `writeup.md` for the full deployment strategy.
