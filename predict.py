"""CLI entrypoint for fraud prediction on new claims."""

import argparse
import json
import sys

from src.models.predictor import FraudPredictor
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Predict fraud probability for a claim")
    parser.add_argument(
        "claim_json",
        type=str,
        help='JSON string with claim data, e.g. \'{"claim_amount": 5000, ...}\'',
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fraud probability threshold (default: 0.5)",
    )
    args = parser.parse_args()

    try:
        claim = json.loads(args.claim_json)
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON: %s", e)
        sys.exit(1)

    try:
        predictor = FraudPredictor(threshold=args.threshold)
        result = predictor.predict(claim)
        print(json.dumps(result, indent=2))
    except FileNotFoundError as e:
        logger.error("Model not found. Run the training pipeline first: %s", e)
        sys.exit(1)
    except ValueError as e:
        logger.error("Invalid claim data: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
