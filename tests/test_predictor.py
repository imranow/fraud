"""Tests for the fraud detection pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessor import add_derived_features, build_preprocessor, prepare_features


SAMPLE_CLAIM = {
    "claim_id": "CLM-TEST-001",
    "claim_amount": 5000.0,
    "policy_age_days": 100,
    "num_previous_claims": 3,
    "claim_hour": 2,
    "days_to_report": 15,
    "has_police_report": 0,
    "has_witness": 0,
    "claim_type": "theft",
    "region": "London",
    "is_fraudulent": 1,
}

SAMPLE_CLAIM_MISSING = {
    "claim_id": "CLM-TEST-002",
    "claim_amount": None,
    "policy_age_days": 500,
    "num_previous_claims": 0,
    "claim_hour": 14,
    "days_to_report": None,
    "has_police_report": 1,
    "has_witness": 1,
    "claim_type": "property_damage",
    "region": "Scotland",
    "is_fraudulent": 0,
}


class TestDerivedFeatures:
    def test_adds_expected_columns(self):
        df = pd.DataFrame([SAMPLE_CLAIM])
        result = add_derived_features(df)

        assert "log_claim_amount" in result.columns
        assert "claim_to_report_ratio" in result.columns
        assert "is_late_night" in result.columns
        assert "is_new_policy" in result.columns

    def test_late_night_flag(self):
        df = pd.DataFrame([SAMPLE_CLAIM])  # claim_hour=2
        result = add_derived_features(df)
        assert result["is_late_night"].iloc[0] == 1

        daytime = SAMPLE_CLAIM.copy()
        daytime["claim_hour"] = 14
        df2 = pd.DataFrame([daytime])
        result2 = add_derived_features(df2)
        assert result2["is_late_night"].iloc[0] == 0

    def test_new_policy_flag(self):
        df = pd.DataFrame([SAMPLE_CLAIM])  # policy_age_days=100
        result = add_derived_features(df)
        assert result["is_new_policy"].iloc[0] == 1

        old_policy = SAMPLE_CLAIM.copy()
        old_policy["policy_age_days"] = 365
        df2 = pd.DataFrame([old_policy])
        result2 = add_derived_features(df2)
        assert result2["is_new_policy"].iloc[0] == 0

    def test_handles_missing_values(self):
        df = pd.DataFrame([SAMPLE_CLAIM_MISSING])
        result = add_derived_features(df)

        assert result["log_claim_amount"].iloc[0] == 0.0  # log1p(0)
        assert result["claim_to_report_ratio"].iloc[0] == 0.0

    def test_does_not_modify_original(self):
        df = pd.DataFrame([SAMPLE_CLAIM])
        original_cols = set(df.columns)
        add_derived_features(df)
        assert set(df.columns) == original_cols


class TestPreprocessor:
    def test_build_preprocessor_returns_column_transformer(self):
        preprocessor = build_preprocessor()
        assert hasattr(preprocessor, "fit_transform")
        assert hasattr(preprocessor, "transform")

    def test_preprocessor_fits_and_transforms(self):
        claims = [SAMPLE_CLAIM, SAMPLE_CLAIM_MISSING] * 5
        df = pd.DataFrame(claims)
        X, y = prepare_features(df)

        preprocessor = build_preprocessor()
        X_transformed = preprocessor.fit_transform(X)

        assert X_transformed.shape[0] == len(claims)
        assert not np.isnan(X_transformed).any()  # No NaNs after imputation

    def test_prepare_features_splits_target(self):
        df = pd.DataFrame([SAMPLE_CLAIM])
        X, y = prepare_features(df)

        assert "is_fraudulent" not in X.columns
        assert "claim_id" not in X.columns
        assert len(y) == 1
        assert y.iloc[0] == 1
