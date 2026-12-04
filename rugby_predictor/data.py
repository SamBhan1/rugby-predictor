"""Data loading and validation for the Goff Rugby Report match export."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path


DATE_FORMATS = ("%m.%d.%y", "%m.%d.%Y", "%m/%d/%y", "%m/%d/%Y", "%Y-%m-%d")
TEAM_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class Match:
    match_date: date
    away_team: str
    home_team: str
    away_score: int
    home_score: int
    match_url: str = ""
    neutral: bool = False

    @property
    def result(self) -> str:
        if self.home_score > self.away_score:
            return "home"
        if self.home_score < self.away_score:
            return "away"
        return "draw"


@dataclass
class DataQuality:
    total_rows: int = 0
    usable_matches: int = 0
    skipped_non_final: int = 0
    skipped_missing_fields: int = 0
    skipped_invalid_scores: int = 0
    duplicate_rows: int = 0
    nonstandard_scores: list[str] | None = None

    def __post_init__(self) -> None:
        if self.nonstandard_scores is None:
            self.nonstandard_scores = []

    def as_dict(self) -> dict:
        return {
            "total_rows": self.total_rows,
            "usable_matches": self.usable_matches,
            "skipped_non_final": self.skipped_non_final,
            "skipped_missing_fields": self.skipped_missing_fields,
            "skipped_invalid_scores": self.skipped_invalid_scores,
            "duplicate_rows": self.duplicate_rows,
            "nonstandard_scores": list(self.nonstandard_scores or []),
        }


def _clean_team(value: str | None) -> str:
    return TEAM_SPACE_RE.sub(" ", (value or "").strip())


def _parse_date(value: str | None) -> date | None:
    text = (value or "").strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _parse_score(value: str | None) -> int | None:
    text = (value or "").strip()
    if not text or not re.fullmatch(r"\d+", text):
        return None
    return int(text)


def _parse_bool(value: str | None) -> bool:
    return (value or "").strip().casefold() in {"1", "true", "yes", "y", "neutral"}


def load_matches(path: str | Path) -> tuple[list[Match], DataQuality]:
    """Load valid completed matches, preserving an auditable quality summary.

    Only rows marked FINAL with non-negative integer scores are training data.
    Scheduled, canceled, unknown-status, incomplete, duplicate, and malformed
    rows are excluded rather than guessed into the training set.
    """

    quality = DataQuality()
    matches: list[Match] = []
    seen_urls: set[str] = set()
    canonical_names: dict[str, str] = {}
    source = Path(path)

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            quality.total_rows += 1
            status = (row.get("status") or "").strip().upper()
            if status != "FINAL":
                quality.skipped_non_final += 1
                continue

            url = (row.get("match_url") or "").strip()
            if url and url in seen_urls:
                quality.duplicate_rows += 1
                continue
            if url:
                seen_urls.add(url)

            match_date = _parse_date(row.get("match_date"))
            away = _clean_team(row.get("away_team"))
            home = _clean_team(row.get("home_team"))
            away_score = _parse_score(row.get("away_score"))
            home_score = _parse_score(row.get("home_score"))
            if not match_date or not away or not home:
                quality.skipped_missing_fields += 1
                continue
            if away_score is None or home_score is None:
                quality.skipped_invalid_scores += 1
                if len(quality.nonstandard_scores or []) < 25:
                    quality.nonstandard_scores.append(url or f"row-{quality.total_rows}")
                continue

            for raw_name in (away, home):
                canonical_names.setdefault(raw_name.casefold(), raw_name)
            away = canonical_names[away.casefold()]
            home = canonical_names[home.casefold()]
            matches.append(Match(match_date, away, home, away_score, home_score, url, _parse_bool(row.get("neutral"))))

    matches.sort(key=lambda item: (item.match_date, item.match_url))
    quality.usable_matches = len(matches)
    return matches, quality


__all__ = ["DataQuality", "Match", "load_matches"]
