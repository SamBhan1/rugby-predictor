"""Small standalone web app for the free college rugby predictor."""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rugby_predictor.model import RugbyModel


ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / "models" / "rugbyhawk_predictor.json"
PAGE = ROOT / "rugby_web" / "index.html"

app = FastAPI(title="College Rugby Predictor", version="1.0.0")


class PredictionRequest(BaseModel):
    home_team: str = Field(min_length=1, max_length=120)
    away_team: str = Field(min_length=1, max_length=120)
    match_date: date | None = None
    neutral: bool = False


@lru_cache(maxsize=1)
def get_model() -> RugbyModel:
    try:
        return RugbyModel.load(ARTIFACT)
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(status_code=503, detail="The college rugby model is unavailable.") from error


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(PAGE, media_type="text/html")


@app.get("/api/teams")
def teams() -> dict[str, list[str]]:
    model = get_model()
    return {"teams": sorted(model.team_states, key=str.casefold)}


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict:
    try:
        return get_model().predict(
            request.home_team,
            request.away_team,
            request.match_date,
            request.neutral,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "college-rugby-predictor"}
