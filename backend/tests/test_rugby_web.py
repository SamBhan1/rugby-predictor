from fastapi.testclient import TestClient

from rugby_web import app


client = TestClient(app)


def test_rugby_web_serves_page_and_teams():
    page = client.get("/")
    assert page.status_code == 200
    assert "College Rugby Predictor" in page.text

    teams = client.get("/api/teams")
    assert teams.status_code == 200
    assert "Brown" in teams.json()["teams"]


def test_rugby_web_predicts_and_supports_neutral_site():
    response = client.post("/api/predict", json={
        "home_team": "Brown",
        "away_team": "Dartmouth",
        "match_date": "2026-11-15",
        "neutral": True,
    })
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_result"] == "home"
    assert body["neutral"] is True
    assert set(body["probabilities"]) == {"home", "away", "draw"}


def test_rugby_web_team_names_are_case_insensitive():
    response = client.post("/api/predict", json={
        "home_team": "brown",
        "away_team": "DARTMOUTH",
    })
    assert response.status_code == 200
    assert response.json()["home_team"] == "Brown"
    assert response.json()["away_team"] == "Dartmouth"


def test_rugby_web_rejects_same_team():
    response = client.post("/api/predict", json={"home_team": "Brown", "away_team": "Brown"})
    assert response.status_code == 400
