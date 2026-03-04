"""ZenML training pipeline for fraud detection (open-source local stack)."""

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing_extensions import Annotated
from zenml import pipeline, step

from src.config import RANDOM_SEED, TEST_SIZE
from src.data.loader import load_claims_data
from src.data.preprocessor import build_preprocessor, prepare_features
from src.models.trainer import run_training
from src.utils.logger import get_logger

logger = get_logger(__name__)


@step
def ingest_data(data_path: str) -> pd.DataFrame:
    """Load and validate claims data."""
    return load_claims_data(data_path)


@step
def preprocess_data(
    df: pd.DataFrame,
) -> Tuple[
    Annotated[np.ndarray, "X_train"],
    Annotated[np.ndarray, "X_test"],
    Annotated[np.ndarray, "y_train"],
    Annotated[np.ndarray, "y_test"],
    Annotated[Any, "preprocessor"],
]:
    """Feature engineering, preprocessing, and train/test split."""
    X, y = prepare_features(df)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    logger.info("Train set: %d samples | Test set: %d samples", len(y_train), len(y_test))
    logger.info(
        "Train fraud rate: %.1f%% | Test fraud rate: %.1f%%",
        y_train.mean() * 100,
        y_test.mean() * 100,
    )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    return X_train, X_test, y_train.values, y_test.values, preprocessor


@step
def train_and_optimize(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    preprocessor: Any,
) -> Dict:
    """Train models with Optuna + MLflow and select the best."""
    return run_training(X_train, y_train, X_test, y_test, preprocessor)


@step
def report_results(training_output: Dict) -> None:
    """Log final summary."""
    best_name = training_output["best_model_name"]
    best_metrics = training_output["best_metrics"]

    logger.info("=" * 50)
    logger.info("PIPELINE COMPLETE")
    logger.info("Best model: %s", best_name)
    logger.info(
        "PR-AUC: %.4f | ROC-AUC: %.4f | F1: %.4f",
        best_metrics["pr_auc"],
        best_metrics["roc_auc"],
        best_metrics["f1"],
    )
    logger.info("=" * 50)


@pipeline(name="fraud_detection_training")
def training_pipeline(data_path: str) -> None:
    """End-to-end fraud detection training pipeline."""
    df = ingest_data(data_path=data_path)
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df=df)
    training_output = train_and_optimize(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        preprocessor=preprocessor,
    )
    report_results(training_output=training_output)
