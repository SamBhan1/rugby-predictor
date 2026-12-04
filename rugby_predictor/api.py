"""Small programmatic API for embedding the predictor in another service."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from .model import RugbyModel


def predict_from_artifact(
    artifact: str | Path,
    *,
    home_team: str,
    away_team: str,
    match_date: date | None = None,
    neutral: bool = False,
) -> dict:
    """Load a validated JSON artifact and return one prediction.

    The artifact path is supplied by the integrating application, not by
    untrusted model content. JSON is used deliberately; no pickle or code
    execution is involved in loading a model.
    """

    return RugbyModel.load(artifact).predict(home_team, away_team, match_date, neutral)


__all__ = ["predict_from_artifact"]
