"""Leakage-aware rugby prediction model with JSON-safe persistence."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error

from .data import DataQuality, Match


FEATURE_NAMES = (
    "elo_difference",
    "home_advantage",
    "games_difference",
    "win_rate_difference",
    "recent_margin_difference",
    "scoring_difference",
    "defence_difference",
    "rest_difference",
)
RESULT_LABELS = {0: "away", 1: "draw", 2: "home"}
LABEL_TO_RESULT = {value: key for key, value in RESULT_LABELS.items()}


@dataclass
class TeamState:
    elo: float = 1500.0
    games: int = 0
    wins: int = 0
    points_for: int = 0
    points_against: int = 0
    margins: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    recent_for: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    recent_against: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    last_date: date | None = None

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.5

    @property
    def avg_margin(self) -> float:
        return float(np.mean(self.margins)) if self.margins else 0.0

    @property
    def avg_for(self) -> float:
        lifetime = self.points_for / self.games if self.games else 0.0
        recent = float(np.mean(self.recent_for)) if self.recent_for else lifetime
        return 0.6 * recent + 0.4 * lifetime

    @property
    def avg_against(self) -> float:
        lifetime = self.points_against / self.games if self.games else 0.0
        recent = float(np.mean(self.recent_against)) if self.recent_against else lifetime
        return 0.6 * recent + 0.4 * lifetime

    def rest_days(self, current_date: date) -> float:
        if self.last_date is None:
            return 30.0
        return float(max(0, (current_date - self.last_date).days))

    def as_dict(self) -> dict:
        return {
            "elo": self.elo,
            "games": self.games,
            "wins": self.wins,
            "points_for": self.points_for,
            "points_against": self.points_against,
            "margins": list(self.margins),
            "recent_for": list(self.recent_for),
            "recent_against": list(self.recent_against),
            "last_date": self.last_date.isoformat() if self.last_date else None,
        }

    @classmethod
    def from_dict(cls, value: dict) -> "TeamState":
        state = cls(
            elo=float(value.get("elo", 1500.0)),
            games=int(value.get("games", 0)),
            wins=int(value.get("wins", 0)),
            points_for=int(value.get("points_for", 0)),
            points_against=int(value.get("points_against", 0)),
        )
        state.margins.extend(float(item) for item in value.get("margins", []))
        state.recent_for.extend(float(item) for item in value.get("recent_for", []))
        state.recent_against.extend(float(item) for item in value.get("recent_against", []))
        last_date = value.get("last_date")
        state.last_date = date.fromisoformat(last_date) if last_date else None
        return state


def _state(states: dict[str, TeamState], team: str) -> TeamState:
    return states.setdefault(team, TeamState())


def _features_for(home: TeamState, away: TeamState, match_date: date, home_advantage_elo: float, neutral: bool = False) -> list[float]:
    home_edge = 0.0 if neutral else home_advantage_elo
    return [
        (home.elo + home_edge) - away.elo,
        0.0 if neutral else 1.0,
        home.games - away.games,
        home.win_rate - away.win_rate,
        home.avg_margin - away.avg_margin,
        home.avg_for - away.avg_for,
        away.avg_against - home.avg_against,
        home.rest_days(match_date) - away.rest_days(match_date),
    ]


def _update_state(state: TeamState, points_for: int, points_against: int, match_date: date, won: bool, elo: float) -> None:
    state.elo = elo
    state.games += 1
    state.wins += int(won)
    state.points_for += points_for
    state.points_against += points_against
    state.margins.append(float(points_for - points_against))
    state.recent_for.append(float(points_for))
    state.recent_against.append(float(points_against))
    state.last_date = match_date


def build_training_rows(matches: list[Match], *, elo_k: float = 20.0, home_advantage_elo: float = 50.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, TeamState]]:
    """Create pre-match features by updating team state only after each result."""

    states: dict[str, TeamState] = {}
    feature_rows: list[list[float]] = []
    outcomes: list[int] = []
    margins: list[float] = []
    totals: list[float] = []

    for match in matches:
        home = _state(states, match.home_team)
        away = _state(states, match.away_team)
        feature_rows.append(_features_for(home, away, match.match_date, home_advantage_elo, match.neutral))
        outcomes.append(LABEL_TO_RESULT[match.result])
        margins.append(float(match.home_score - match.away_score))
        totals.append(float(match.home_score + match.away_score))

        home_edge = 0.0 if match.neutral else home_advantage_elo
        expected_home = 1.0 / (1.0 + 10.0 ** (-(((home.elo + home_edge) - away.elo) / 400.0)))
        actual_home = 1.0 if match.home_score > match.away_score else 0.0 if match.home_score < match.away_score else 0.5
        change = elo_k * (actual_home - expected_home)
        _update_state(home, match.home_score, match.away_score, match.match_date, match.home_score > match.away_score, home.elo + change)
        _update_state(away, match.away_score, match.home_score, match.match_date, match.away_score > match.home_score, away.elo - change)

    return np.asarray(feature_rows, dtype=float), np.asarray(outcomes, dtype=int), np.asarray(margins, dtype=float), np.asarray(totals, dtype=float), states


def _standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    return (x - mean) / scale, mean, scale


def _standardize(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (x - mean) / scale


def _safe_log_loss(y: np.ndarray, probabilities: np.ndarray, classes: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return 0.0
    # A chronological holdout can contain a result class that was absent from
    # the training window. Expand to the fixed three-class rugby result space
    # so the metric remains meaningful instead of raising from sklearn.
    full = np.full((len(probabilities), len(RESULT_LABELS)), 1e-12, dtype=float)
    for index, label in enumerate(classes.tolist()):
        full[:, int(label)] = probabilities[:, index]
    full /= full.sum(axis=1, keepdims=True)
    return float(log_loss(y, full, labels=list(RESULT_LABELS)))


def _fit_bundle(x: np.ndarray, y: np.ndarray, margins: np.ndarray, totals: np.ndarray) -> dict:
    x_scaled, mean, scale = _standardize_fit(x)
    classifier = LogisticRegression(max_iter=2_000, multi_class="auto", random_state=42)
    classifier.fit(x_scaled, y)
    margin_model = Ridge(alpha=8.0).fit(x_scaled, margins)
    total_model = Ridge(alpha=8.0).fit(x_scaled, totals)
    return {
        "feature_mean": mean.tolist(),
        "feature_scale": scale.tolist(),
        "classes": classifier.classes_.tolist(),
        "classifier_coef": classifier.coef_.tolist(),
        "classifier_intercept": classifier.intercept_.tolist(),
        "margin_coef": margin_model.coef_.tolist(),
        "margin_intercept": float(margin_model.intercept_),
        "total_coef": total_model.coef_.tolist(),
        "total_intercept": float(total_model.intercept_),
    }


def _bundle_probabilities(bundle: dict, x: np.ndarray) -> np.ndarray:
    scaled = _standardize(x, np.asarray(bundle["feature_mean"], dtype=float), np.asarray(bundle["feature_scale"], dtype=float))
    coefficients = np.asarray(bundle["classifier_coef"], dtype=float)
    intercept = np.asarray(bundle["classifier_intercept"], dtype=float)
    classes = np.asarray(bundle["classes"], dtype=int)
    if len(classes) == 2 and coefficients.shape[0] == 1:
        logits = scaled @ coefficients[0] + intercept[0]
        positive = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        return np.column_stack([1.0 - positive, positive])
    logits = scaled @ coefficients.T + intercept
    logits = np.atleast_2d(logits)
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _bundle_regression(bundle: dict, x: np.ndarray, prefix: str) -> float:
    scaled = _standardize(x, np.asarray(bundle["feature_mean"], dtype=float), np.asarray(bundle["feature_scale"], dtype=float))
    coef = np.asarray(bundle[f"{prefix}_coef"], dtype=float)
    intercept = float(bundle[f"{prefix}_intercept"])
    return float((scaled @ coef + intercept).reshape(-1)[0])


def _metrics(bundle: dict, x: np.ndarray, y: np.ndarray, margins: np.ndarray, totals: np.ndarray) -> dict:
    probs = _bundle_probabilities(bundle, x)
    classes = np.asarray(bundle["classes"], dtype=int)
    predictions = classes[np.argmax(probs, axis=1)]
    predicted_margin = np.asarray([_bundle_regression(bundle, row.reshape(1, -1), "margin") for row in x])
    predicted_total = np.asarray([_bundle_regression(bundle, row.reshape(1, -1), "total") for row in x])
    return {
        "rows": int(len(y)),
        "accuracy": round(float(accuracy_score(y, predictions)), 4) if len(y) else 0.0,
        "log_loss": round(_safe_log_loss(y, probs, classes), 4) if len(y) else 0.0,
        "margin_mae": round(float(mean_absolute_error(margins, predicted_margin)), 4) if len(y) else 0.0,
        "total_points_mae": round(float(mean_absolute_error(totals, predicted_total)), 4) if len(y) else 0.0,
        "within_7_margin_rate": round(float(np.mean(np.abs(predicted_margin - margins) <= 7.0)), 4) if len(y) else 0.0,
    }


@dataclass
class RugbyModel:
    bundle: dict
    team_states: dict[str, TeamState]
    metrics: dict
    data_quality: dict
    trained_matches: int
    source_csv: str
    elo_k: float = 20.0
    home_advantage_elo: float = 50.0

    def _lookup_state(self, team: str) -> tuple[str, TeamState, bool]:
        query = " ".join(team.split()).strip()
        for name, state in self.team_states.items():
            if name.casefold() == query.casefold():
                return name, state, True
        return query, TeamState(), False

    def predict(self, home_team: str, away_team: str, match_date: date | None = None, neutral: bool = False) -> dict:
        if not home_team.strip() or not away_team.strip():
            raise ValueError("home_team and away_team are required")
        if home_team.casefold().strip() == away_team.casefold().strip():
            raise ValueError("home_team and away_team must be different")
        current_date = match_date or date.today()
        home_name, home, home_known = self._lookup_state(home_team)
        away_name, away, away_known = self._lookup_state(away_team)
        features = np.asarray([_features_for(home, away, current_date, self.home_advantage_elo, neutral)], dtype=float)
        probabilities = _bundle_probabilities(self.bundle, features)[0]
        classes = [int(value) for value in self.bundle["classes"]]
        result_probabilities = {RESULT_LABELS[label]: round(float(probabilities[index]), 6) for index, label in enumerate(classes)}
        for label in RESULT_LABELS.values():
            result_probabilities.setdefault(label, 0.0)
        predicted_result = max(result_probabilities, key=result_probabilities.get)
        margin = _bundle_regression(self.bundle, features, "margin")
        total = max(0.0, _bundle_regression(self.bundle, features, "total"))
        margin = max(-total, min(total, margin))
        home_points = max(0.0, (total + margin) / 2.0)
        away_points = max(0.0, (total - margin) / 2.0)
        warnings = []
        if not home_known:
            warnings.append(f"Unknown home team {home_name!r}; neutral team history was used.")
        if not away_known:
            warnings.append(f"Unknown away team {away_name!r}; neutral team history was used.")
        return {
            "home_team": home_name,
            "away_team": away_name,
            "predicted_result": predicted_result,
            "probabilities": result_probabilities,
            "confidence": round(max(result_probabilities.values()), 6),
            "expected_home_points": round(home_points, 1),
            "expected_away_points": round(away_points, 1),
            "expected_margin_home_minus_away": round(margin, 1),
            "expected_total_points": round(total, 1),
            "match_date": current_date.isoformat(),
            "neutral": neutral,
            "warnings": warnings,
            "model_metrics": self.metrics,
        }

    def to_dict(self) -> dict:
        return {
            "format": "agentshield.rugby-predictor.v1",
            "source_csv": self.source_csv,
            "trained_matches": self.trained_matches,
            "elo_k": self.elo_k,
            "home_advantage_elo": self.home_advantage_elo,
            "bundle": self.bundle,
            "team_states": {name: state.as_dict() for name, state in self.team_states.items()},
            "metrics": self.metrics,
            "data_quality": self.data_quality,
        }

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RugbyModel":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if value.get("format") != "agentshield.rugby-predictor.v1":
            raise ValueError("Unsupported rugby predictor artifact format")
        return cls(
            bundle=value["bundle"],
            team_states={name: TeamState.from_dict(state) for name, state in value["team_states"].items()},
            metrics=value.get("metrics", {}),
            data_quality=value.get("data_quality", {}),
            trained_matches=int(value.get("trained_matches", 0)),
            source_csv=str(value.get("source_csv", "")),
            elo_k=float(value.get("elo_k", 20.0)),
            home_advantage_elo=float(value.get("home_advantage_elo", 50.0)),
        )


def train_model(
    matches: list[Match],
    data_quality: DataQuality | None = None,
    *,
    source_csv: str = "",
    elo_k: float = 20.0,
    home_advantage_elo: float = 50.0,
) -> RugbyModel:
    if len(matches) < 20:
        raise ValueError("At least 20 completed matches are required to train the predictor")
    x, y, margins, totals, states = build_training_rows(matches, elo_k=elo_k, home_advantage_elo=home_advantage_elo)
    split = max(10, min(len(matches) - 1, int(len(matches) * 0.8)))
    evaluation_bundle = _fit_bundle(x[:split], y[:split], margins[:split], totals[:split])
    holdout_metrics = _metrics(evaluation_bundle, x[split:], y[split:], margins[split:], totals[split:])
    final_bundle = _fit_bundle(x, y, margins, totals)
    metrics = {
        "chronological_split": {"train_rows": split, "holdout_rows": len(matches) - split},
        "holdout": holdout_metrics,
        "training": _metrics(final_bundle, x, y, margins, totals),
    }
    return RugbyModel(
        bundle=final_bundle,
        team_states=states,
        metrics=metrics,
        data_quality=data_quality.as_dict() if data_quality else {},
        trained_matches=len(matches),
        source_csv=source_csv,
        elo_k=elo_k,
        home_advantage_elo=home_advantage_elo,
    )


__all__ = ["FEATURE_NAMES", "RugbyModel", "build_training_rows", "train_model"]
