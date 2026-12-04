# Rugby Predictor

A transparent, time-aware model that predicts rugby match results, expected points and expected margin for a home/away matchup. You can use it from the command line, from Python, or through a small FastAPI web app. It also includes a rate-limited importer for public college Division 1 data from RugbyHawk.

> A forecasting tool for fun and analysis, not betting or wagering advice.

## How it works

- **No look-ahead.** Matches are processed in date order. Features for each match come only from what was known *before* kickoff, then the result updates each team's state.
- **Team state** combines Elo strength, win rate, recent five-match margin, recency-weighted attack/defence scoring, rest days and explicit home advantage.
- **Models.** A standardized logistic model gives win/draw/loss probabilities. Ridge regressors estimate total points and margin.
- **Honest evaluation.** A chronological 80/20 holdout (not a random split) is scored before the final model is retrained on all the data.
- **Safe artifacts.** Models are saved as plain JSON with a format check. Loading never uses pickle, `eval` or `exec`.

## Results on held-out matches

| Model | Data | Holdout | Result accuracy | Log loss | Margin MAE |
|---|---|---:|---:|---:|---:|
| General | 1,388 completed matches (Goff scrape) | 278 | 0.712 | 0.580 | 27.0 pts |
| College D1 top 25 | 2,147 matches (RugbyHawk) | 430 | 0.828 | 0.418 | 17.8 pts |

The two models cover different populations, so their scores are not directly comparable. The college model is narrower and its teams are stronger and more consistent. These numbers describe these sources and splits, not future seasons. The model does not yet use lineups, injuries, weather, travel or betting-market data.

## Quick start

From the repository root:

```powershell
python -m pip install -r requirements-rugby.txt

# Predict with the bundled college model
python -m rugby_predictor.cli predict --artifact models/rugbyhawk_predictor.json --home "Brown" --away "Dartmouth" --date 2026-11-15

# Web app at http://127.0.0.1:8010
python -m uvicorn rugby_web:app --host 127.0.0.1 --port 8010
```

From Python:

```python
from rugby_predictor import predict_from_artifact

prediction = predict_from_artifact("models/rugby_predictor.json", home_team="Brown", away_team="Dartmouth")
```

### Retrain from the data

```powershell
# General model from the bundled CSV
python -m rugby_predictor.cli train --csv project-docs/goff-rugby-matches.csv --artifact models/rugby_predictor.json

# Refresh the RugbyHawk college data, then retrain
python scrape_rugbyhawk.py --max-teams 25 --delay 0.6 --workers 1
python prepare_rugbyhawk_training.py
python -m rugby_predictor.cli train --csv project-docs/rugbyhawk-training.csv --artifact models/rugbyhawk_predictor.json
```

## Layout

| Path | What |
|---|---|
| `rugby_predictor/` | Data loading and validation, features, model, CLI and Python API |
| `rugby_web.py`, `rugby_web/` | FastAPI app and its single-page front end |
| `scrape_rugbyhawk.py`, `prepare_rugbyhawk_training.py` | Read-only, rate-limited RugbyHawk importer and training-set builder |
| `scrape_goff_matches.py` | Scraper for the general match CSV |
| `models/` | Trained JSON model artifacts |
| `project-docs/` | Match and ranking CSVs, plus the [full design notes](project-docs/rugby-predictor.md) |
| `backend/tests/` | Unit, integration and CLI tests |

## Tests

```powershell
python -m pytest -q
```
