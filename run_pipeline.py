"""CLI entrypoint to run the fraud detection training pipeline."""

import argparse
import sys

from src.pipelines.training_pipeline import training_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run fraud detection training pipeline")
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to claims_data.csv",
    )
    args = parser.parse_args()

    logger.info("Starting fraud detection training pipeline")
    logger.info("Data path: %s", args.data_path)

    try:
        training_pipeline(data_path=args.data_path)
        logger.info("Pipeline completed successfully")
    except Exception as e:
        logger.error("Pipeline failed: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
