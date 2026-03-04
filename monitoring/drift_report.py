"""Evidently data drift detection for fraud model monitoring.

Compares incoming claim data against the training data distribution
to detect feature drift, prediction drift, and data quality issues.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, OUTPUTS_DIR, TARGET_COLUMN
from src.utils.logger import get_logger

logger = get_logger(__name__)


def generate_drift_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    output_path: Path | None = None,
) -> Report:
    """Generate an Evidently drift report comparing reference and current data.

    Args:
        reference_data: Training data (baseline distribution).
        current_data: New incoming data to check for drift.
        output_path: Where to save the HTML report.

    Returns:
        Evidently Report object.
    """
    column_mapping = ColumnMapping(
        target=TARGET_COLUMN if TARGET_COLUMN in current_data.columns else None,
        numerical_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )

    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    report.run(
        reference_data=reference_data,
        current_data=current_data,
        column_mapping=column_mapping,
    )

    output_path = output_path or OUTPUTS_DIR / "drift_report.html"
    report.save_html(str(output_path))
    logger.info("Drift report saved to %s", output_path)

    return report


def main():
    parser = argparse.ArgumentParser(description="Generate data drift report")
    parser.add_argument("--reference", type=str, required=True, help="Path to training data CSV")
    parser.add_argument("--current", type=str, required=True, help="Path to new data CSV")
    parser.add_argument("--output", type=str, default=None, help="Output path for HTML report")
    args = parser.parse_args()

    reference = pd.read_csv(args.reference)
    current = pd.read_csv(args.current)
    output_path = Path(args.output) if args.output else None

    generate_drift_report(reference, current, output_path)


if __name__ == "__main__":
    main()
