import csv
import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from rugby_predictor.data import load_matches
from rugby_predictor.api import predict_from_artifact
from rugby_predictor.model import RugbyModel, build_training_rows, train_model


def _write_csv(path, rows):
    fields = ["match_date", "status", "away_team", "away_score", "home_team", "home_score", "neutral", "match_url"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _synthetic_rows(count=40):
    rows = []
    for index in range(count):
        home = "Strong RFC" if index % 2 == 0 else "North RFC"
        away = "North RFC" if index % 2 == 0 else "Strong RFC"
        home_score = 30 if home == "Strong RFC" else 14
        away_score = 14 if away == "North RFC" else 30
        rows.append({
            "match_date": (date(2025, 1, 1) + timedelta(days=index)).strftime("%m.%d.%y"),
            "status": "FINAL",
            "away_team": away,
            "away_score": away_score,
            "home_team": home,
            "home_score": home_score,
            "match_url": f"https://example.test/matches/{index}",
        })
    return rows


def test_loader_excludes_non_final_and_invalid_rows(tmp_path):
    path = tmp_path / "matches.csv"
    rows = _synthetic_rows(20) + [
        {"match_date": "01.30.25", "status": "SCHEDULED", "away_team": "A", "away_score": "", "home_team": "B", "home_score": "", "match_url": "scheduled"},
        {"match_date": "01.31.25", "status": "FINAL", "away_team": "A", "away_score": "-3", "home_team": "B", "home_score": "10", "match_url": "invalid"},
    ]
    _write_csv(path, rows)
    matches, quality = load_matches(path)
    assert len(matches) == 20
    assert quality.skipped_non_final == 1
    assert quality.skipped_invalid_scores == 1


def test_features_use_only_pre_match_state():
    rows = _synthetic_rows(4)
    path_matches = []
    from rugby_predictor.data import Match

    for row in rows:
        path_matches.append(Match(date.fromisoformat("2025-01-01") + timedelta(days=len(path_matches)), row["away_team"], row["home_team"], row["away_score"], row["home_score"], row["match_url"]))
    x, y, margins, totals, states = build_training_rows(path_matches)
    assert x.shape == (4, 8)
    assert x[0, 0] == pytest.approx(50.0)
    assert x[1, 0] != x[0, 0]
    assert len(states) == 2


def test_neutral_site_is_preserved_and_removes_home_edge(tmp_path):
    path = tmp_path / "neutral.csv"
    rows = _synthetic_rows(20)
    for row in rows:
        row["neutral"] = "yes"
    _write_csv(path, rows)
    matches, _ = load_matches(path)
    assert matches[0].neutral is True
    x, *_ = build_training_rows(matches[:2])
    assert x[0, 1] == 0.0


def test_train_save_load_and_predict(tmp_path):
    from rugby_predictor.data import Match

    matches = [
        Match(date(2025, 1, 1) + timedelta(days=i), "North RFC", "Strong RFC", 14, 30, str(i)) if i % 2 == 0 else Match(date(2025, 1, 1) + timedelta(days=i), "Strong RFC", "North RFC", 30, 14, str(i))
        for i in range(40)
    ]
    model = train_model(matches, source_csv="synthetic.csv")
    artifact = tmp_path / "model.json"
    model.save(artifact)
    loaded = RugbyModel.load(artifact)
    prediction = loaded.predict("Strong RFC", "North RFC", date(2025, 3, 1))
    assert prediction["predicted_result"] == "home"
    assert prediction["probabilities"]["home"] > prediction["probabilities"]["away"]
    assert artifact.read_text(encoding="utf-8").startswith("{")
    json.loads(artifact.read_text(encoding="utf-8"))


def test_programmatic_api_rejects_wrong_artifact_format(tmp_path):
    artifact = tmp_path / "not-a-model.json"
    artifact.write_text(json.dumps({"format": "unknown"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported rugby predictor artifact"):
        predict_from_artifact(artifact, home_team="A", away_team="B")


def test_real_goff_csv_training_smoke():
    csv_path = next(
        parent / "project-docs" / "goff-rugby-matches.csv"
        for parent in Path(__file__).resolve().parents
        if (parent / "project-docs" / "goff-rugby-matches.csv").exists()
    )
    matches, quality = load_matches(csv_path)
    assert quality.total_rows >= 1400
    assert len(matches) >= 1000
    model = train_model(matches, quality, source_csv=str(csv_path))
    assert model.metrics["holdout"]["rows"] > 0
