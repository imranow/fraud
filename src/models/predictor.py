"""Production prediction interface for fraud detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import FRAUD_THRESHOLD, MODELS_DIR, MODEL_FILENAME, PREPROCESSOR_FILENAME
from src.data.preprocessor import add_derived_features
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FraudPredictor:
    """Load a trained model and preprocessor to predict fraud on new claims.

    Usage:
        predictor = FraudPredictor()
        result = predictor.predict({
            "claim_id": "CLM-99999",
            "claim_amount": 5000.0,
            "policy_age_days": 100,
            "num_previous_claims": 3,
            "claim_hour": 2,
            "days_to_report": 15,
            "has_police_report": 0,
            "has_witness": 0,
            "claim_type": "theft",
            "region": "London",
        })
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        preprocessor_path: str | Path | None = None,
        threshold: float = FRAUD_THRESHOLD,
    ):
        model_path = Path(model_path or MODELS_DIR / MODEL_FILENAME)
        preprocessor_path = Path(preprocessor_path or MODELS_DIR / PREPROCESSOR_FILENAME)

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not preprocessor_path.exists():
            raise FileNotFoundError(f"Preprocessor not found: {preprocessor_path}")

        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.threshold = threshold

        logger.info("Loaded model from %s", model_path)
        logger.info("Loaded preprocessor from %s", preprocessor_path)

    def predict(self, claim: dict[str, Any]) -> dict[str, Any]:
        """Predict fraud probability for a single claim.

        Args:
            claim: Dictionary with claim features (see class docstring for schema).

        Returns:
            Dictionary with claim_id, fraud_probability, and is_fraudulent flag.

        Raises:
            ValueError: If required fields are missing.
        """
        required_fields = [
            "claim_amount", "policy_age_days", "num_previous_claims",
            "claim_hour", "days_to_report", "has_police_report",
            "has_witness", "claim_type", "region",
        ]

        missing = [f for f in required_fields if f not in claim]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        claim_id = claim.get("claim_id", "unknown")
        logger.info("Predicting fraud for claim %s", claim_id)

        df = pd.DataFrame([claim])
        df = add_derived_features(df)
        X = self.preprocessor.transform(df)

        prob = float(self.model.predict_proba(X)[:, 1][0])
        is_fraud = prob >= self.threshold

        result = {
            "claim_id": claim_id,
            "fraud_probability": round(prob, 4),
            "is_fraudulent": bool(is_fraud),
        }

        logger.info("Prediction: %s", result)
        return result

    def predict_batch(self, claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Predict fraud probability for multiple claims."""
        return [self.predict(claim) for claim in claims]
