# Rugby Match Predictor

This feature trains a transparent, time-aware rugby predictor from the public match CSV at `project-docs/goff-rugby-matches.csv`. It estimates the result, expected points, and expected margin for a home/away matchup. It is a forecasting tool, not betting or wagering advice.

The project also includes a free RugbyHawk importer for college Division 1 data. RugbyHawk supplies dated team histories, scores, neutral-site flags, and ranking information. The bounded import currently covers the top 25 ranked teams and produces `project-docs/rugbyhawk-matches.csv` plus a specialized `models/rugbyhawk_predictor.json` artifact.

## Workflow

1. The loader keeps completed matches only, validates dates, team names, and non-negative integer scores, and records skipped rows instead of guessing.
2. Matches are sorted chronologically. For every match, features are generated from the team state *before* that match, then the result updates the state. This prevents future scores from leaking into earlier features.
3. Team state combines Elo strength, games played, win rate, recent five-match margin, recency-weighted attack/defense scoring, and rest days. Recent points for/against are weighted 60% and lifetime averages 40%. Home advantage is represented explicitly.
4. A standardized logistic model estimates away/draw/home probabilities. Ridge regressors estimate total points and home-minus-away margin.
5. Evaluation uses a chronological 80/20 holdout rather than a random split. The final artifact is retrained on all usable historical matches only after the holdout is recorded.

## Run it

From `C:\Users\sara\AiLiability`:

```cmd
python -m pip install -r requirements-rugby.txt
python -m rugby_predictor.cli train --csv project-docs/goff-rugby-matches.csv --artifact models/rugby_predictor.json
python -m rugby_predictor.cli predict --artifact models/rugby_predictor.json --home "Brown" --away "Dartmouth" --date 2026-11-15
python scrape_rugbyhawk.py --max-teams 25 --delay 0.6 --workers 1
python prepare_rugbyhawk_training.py
python -m rugby_predictor.cli train --csv project-docs/rugbyhawk-training.csv --artifact models/rugbyhawk_predictor.json
python -m rugby_predictor.cli predict --artifact models/rugbyhawk_predictor.json --home "Brown" --away "Dartmouth" --date 2026-11-15
python -m uvicorn rugby_web:app --host 127.0.0.1 --port 8010
```

Then open `http://127.0.0.1:8010` in a browser. The web app loads the 213 teams represented in the specialized artifact, accepts free-text team names, supports a neutral-site checkbox, and returns result probabilities, confidence, expected scores, and warnings for unknown teams. The server keeps the artifact path fixed on the server; callers cannot submit arbitrary model paths.

The same functionality is available to Python code:

```python
from rugby_predictor import predict_from_artifact

prediction = predict_from_artifact(
    "models/rugby_predictor.json",
    home_team="Brown",
    away_team="Dartmouth",
)
```

## Current data evidence

The supplied scrape contains 1,485 source rows. The trainer used 1,388 completed matches, skipped 96 non-final rows and one invalid-score row, and found no duplicate match URLs. One source row has a nonstandard negative score and is reported in data quality while being excluded from training; it is not silently corrected.

The current chronological holdout contains 278 matches and achieved:

| Metric | Holdout |
| --- | ---: |
| Result accuracy | 0.7122 |
| Result log loss | 0.5799 |
| Margin MAE | 26.9703 points |
| Total-points MAE | 15.9841 points |
| Predictions within 7 margin points | 0.1655 |

The prior version scored 0.7050 accuracy and 0.5811 log loss on the same holdout. This is a modest improvement, not proof that the model will generalize to every competition or future season.

The specialized RugbyHawk top-25 college model contains 2,147 deduplicated matches and achieved 0.8279 accuracy on its 430-match chronological holdout, with 0.4177 log loss and 17.8308-point margin MAE. This result is not directly comparable to the broader Goff model: it covers a narrower, stronger Division 1 population and should be reported separately rather than advertised as 82.79% accuracy for all rugby.

These metrics describe this source and split; they are not a guarantee of future performance. The model does not yet use lineups, injuries, weather, venue geometry, travel, competition strength, referee, or market data. Free public-data enrichment is possible, but venue coordinates and consistent coverage must be joined before weather features can be used without introducing missing-data bias. Those remain next improvements, together with calibration and walk-forward backtesting across multiple seasons.

## Security and quality gates

- Artifacts are plain JSON with a checked format identifier; loading does not use pickle, joblib, `eval`, or `exec`.
- The predictor package makes no network calls and treats CSV fields as data.
- The RugbyHawk importer is separate, read-only, rate-limited, and bounded by default; it preserves source URLs and skipped-page records. It does not bypass access controls.
- RugbyHawk rating changes are stored as audit fields. The predictor reconstructs its own chronological rating state from match outcomes instead of using a post-match rating as a pre-match feature.
- Unit coverage checks validation, pre-match feature construction, binary-class probability handling, serialization, and malformed artifacts.
- Integration coverage trains against the real Goff CSV and exercises the programmatic prediction API.
- Functional coverage runs the real CLI train and predict commands.
- Run the gates with:

```cmd
python -m pytest backend/tests/test_rugby_predictor.py -q
python -m pytest -q
python -m compileall -q rugby_predictor
```

Use `rg -n "pickle|joblib|eval\(|exec\(|subprocess|os\.system|Popen" rugby_predictor` as a quick static security check. A model trained from this dataset should be reviewed before production use, especially for source freshness, calibration, drift, and access controls around any service that exposes predictions.
