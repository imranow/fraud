"""Central configuration for the fraud detection pipeline."""

import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# Random seed for reproducibility
RANDOM_SEED = 42

# Data schema
EXPECTED_COLUMNS = [
    "claim_id",
    "claim_amount",
    "policy_age_days",
    "num_previous_claims",
    "claim_hour",
    "days_to_report",
    "has_police_report",
    "has_witness",
    "claim_type",
    "region",
    "is_fraudulent",
]

TARGET_COLUMN = "is_fraudulent"
ID_COLUMN = "claim_id"

# Feature groups
NUMERIC_FEATURES = [
    "claim_amount",
    "policy_age_days",
    "num_previous_claims",
    "claim_hour",
    "days_to_report",
]

BINARY_FEATURES = ["has_police_report", "has_witness"]

CATEGORICAL_FEATURES = ["claim_type", "region"]

# Features with known missing values
IMPUTABLE_FEATURES = ["claim_amount", "days_to_report"]

# Train/test split
TEST_SIZE = 0.2

# Optuna
OPTUNA_N_TRIALS = 50
OPTUNA_CV_FOLDS = 5

# MLflow
MLFLOW_EXPERIMENT_NAME = "fraud-detection"
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"file://{PROJECT_ROOT / 'mlruns'}"
)

# Model artifacts
MODEL_FILENAME = "best_model.joblib"
PREPROCESSOR_FILENAME = "preprocessor.joblib"

# Fraud probability threshold
FRAUD_THRESHOLD = 0.5
