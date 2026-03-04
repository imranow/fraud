"""Model training with Optuna hyperparameter optimization and MLflow tracking."""

from __future__ import annotations

from typing import Any

import joblib
import mlflow
import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.config import (
    FRAUD_THRESHOLD,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODELS_DIR,
    MODEL_FILENAME,
    OPTUNA_CV_FOLDS,
    OPTUNA_N_TRIALS,
    PREPROCESSOR_FILENAME,
    RANDOM_SEED,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def evaluate_model(
    model: Any, X_test: np.ndarray, y_test: np.ndarray, model_name: str
) -> dict[str, float]:
    """Evaluate a trained model and return metrics.

    Args:
        model: Trained classifier with predict_proba.
        X_test: Test feature matrix.
        y_test: Test target array.
        model_name: Name for logging.

    Returns:
        Dictionary of evaluation metrics.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= FRAUD_THRESHOLD).astype(int)

    metrics = {
        "pr_auc": average_precision_score(y_test, y_prob),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
    }

    logger.info("--- %s Evaluation ---", model_name)
    logger.info("PR-AUC: %.4f | ROC-AUC: %.4f | F1: %.4f", metrics["pr_auc"], metrics["roc_auc"], metrics["f1"])
    logger.info("Confusion Matrix:\n%s", confusion_matrix(y_test, y_pred))
    logger.info("Classification Report:\n%s", classification_report(y_test, y_pred))

    return metrics


def train_logistic_regression(
    X_train: np.ndarray, y_train: np.ndarray
) -> LogisticRegression:
    """Train a baseline Logistic Regression model."""
    logger.info("Training Logistic Regression baseline")
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_SEED,
        solver="lbfgs",
    )
    model.fit(X_train, y_train)
    return model


def _lgbm_objective(
    trial: optuna.Trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> float:
    """Optuna objective function for LightGBM hyperparameter tuning.

    Maximizes PR-AUC via stratified cross-validation.
    """
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", n_neg / n_pos * 0.8, n_neg / n_pos * 1.2),
        "objective": "binary",
        "random_state": RANDOM_SEED,
        "verbose": -1,
    }

    model = LGBMClassifier(**params)
    cv = StratifiedKFold(n_splits=OPTUNA_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1
    )

    mean_score = scores.mean()

    # Log trial to MLflow
    with mlflow.start_run(nested=True, run_name=f"lgbm_trial_{trial.number}"):
        mlflow.log_params(params)
        mlflow.log_metric("cv_pr_auc_mean", mean_score)
        mlflow.log_metric("cv_pr_auc_std", scores.std())

    return mean_score


def train_lgbm_with_optuna(
    X_train: np.ndarray, y_train: np.ndarray
) -> LGBMClassifier:
    """Train LightGBM with Optuna hyperparameter optimization.

    Runs OPTUNA_N_TRIALS trials, each evaluated with stratified CV.
    All trials are logged to MLflow.
    """
    logger.info(
        "Starting Optuna optimization (%d trials, %d-fold CV)",
        OPTUNA_N_TRIALS,
        OPTUNA_CV_FOLDS,
    )

    study = optuna.create_study(direction="maximize", study_name="lgbm_fraud_detection")
    study.optimize(
        lambda trial: _lgbm_objective(trial, X_train, y_train),
        n_trials=OPTUNA_N_TRIALS,
        show_progress_bar=True,
    )

    logger.info("Best trial PR-AUC: %.4f", study.best_value)
    logger.info("Best parameters: %s", study.best_params)

    # Train final model with best params
    best_params = study.best_params
    best_params["objective"] = "binary"
    best_params["random_state"] = RANDOM_SEED
    best_params["verbose"] = -1

    best_model = LGBMClassifier(**best_params)
    best_model.fit(X_train, y_train)

    return best_model


def run_training(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    preprocessor: Any,
) -> dict[str, Any]:
    """Run full training pipeline: LR baseline + Optuna-tuned LightGBM.

    All experiments are tracked in MLflow. Best model is saved to disk.

    Returns:
        Dictionary with best model, metrics, and model name.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    results = {}

    # --- Logistic Regression Baseline ---
    with mlflow.start_run(run_name="logistic_regression_baseline"):
        lr_model = train_logistic_regression(X_train, y_train)
        lr_metrics = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")

        mlflow.log_params({"model_type": "LogisticRegression", "class_weight": "balanced"})
        mlflow.log_metrics(lr_metrics)
        mlflow.sklearn.log_model(lr_model, "model")

        results["logistic_regression"] = {"model": lr_model, "metrics": lr_metrics}

    # --- LightGBM with Optuna ---
    with mlflow.start_run(run_name="lightgbm_optuna"):
        lgbm_model = train_lgbm_with_optuna(X_train, y_train)
        lgbm_metrics = evaluate_model(lgbm_model, X_test, y_test, "LightGBM (Optuna)")

        mlflow.log_params(lgbm_model.get_params())
        mlflow.log_metrics(lgbm_metrics)
        mlflow.sklearn.log_model(lgbm_model, "model")

        results["lightgbm"] = {"model": lgbm_model, "metrics": lgbm_metrics}

    # --- Select & save best model ---
    best_name = max(results, key=lambda k: results[k]["metrics"]["pr_auc"])
    best_model = results[best_name]["model"]
    best_metrics = results[best_name]["metrics"]

    logger.info("Best model: %s (PR-AUC: %.4f)", best_name, best_metrics["pr_auc"])

    joblib.dump(best_model, MODELS_DIR / MODEL_FILENAME)
    joblib.dump(preprocessor, MODELS_DIR / PREPROCESSOR_FILENAME)
    logger.info("Saved model and preprocessor to %s", MODELS_DIR)

    return {
        "best_model_name": best_name,
        "best_model": best_model,
        "best_metrics": best_metrics,
        "all_results": results,
    }
