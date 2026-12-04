"""Command-line interface for training and querying the rugby predictor."""

from __future__ import annotations

import argparse
import json
from datetime import date

from .data import load_matches
from .model import RugbyModel, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rugby-predictor", description="Train and query a time-aware rugby match predictor.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train a JSON-safe model artifact from a match CSV")
    train.add_argument("--csv", required=True, help="Path to the match CSV")
    train.add_argument("--artifact", default="models/rugby_predictor.json")

    predict = subparsers.add_parser("predict", help="Predict one match from a trained artifact")
    predict.add_argument("--artifact", default="models/rugby_predictor.json")
    predict.add_argument("--home", required=True, help="Home team")
    predict.add_argument("--away", required=True, help="Away team")
    predict.add_argument("--date", default=None, help="Optional match date YYYY-MM-DD")
    predict.add_argument("--neutral", action="store_true", help="Treat the match as neutral-site")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "train":
        matches, quality = load_matches(args.csv)
        model = train_model(matches, quality, source_csv=args.csv)
        model.save(args.artifact)
        print(json.dumps({"artifact": args.artifact, "trained_matches": model.trained_matches, "data_quality": model.data_quality, "metrics": model.metrics}, indent=2))
        return 0

    model = RugbyModel.load(args.artifact)
    match_date = date.fromisoformat(args.date) if args.date else None
    print(json.dumps(model.predict(args.home, args.away, match_date, args.neutral), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
