"""Convert the free RugbyHawk export to the predictor's validated CSV schema."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def convert(source: Path, destination: Path) -> int:
    rows: list[dict[str, str]] = []
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = "|".join(row.get(field, "") for field in ("match_date", "home_team", "away_team", "home_score", "away_score"))
            rows.append({
                "match_date": row["match_date"],
                "status": "FINAL",
                "away_team": row["away_team"],
                "away_score": row["away_score"],
                "home_team": row["home_team"],
                "home_score": row["home_score"],
                "neutral": row.get("neutral", "no"),
                "match_url": f"{row.get('source_url', 'https://rugbyhawk.com')}#match={key}",
            })
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [
            "match_date", "status", "away_team", "away_score", "home_team", "home_score", "neutral", "match_url",
        ])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a RugbyHawk export for predictor training.")
    parser.add_argument("--input", default="project-docs/rugbyhawk-matches.csv")
    parser.add_argument("--output", default="project-docs/rugbyhawk-training.csv")
    args = parser.parse_args()
    print(f"Wrote {convert(Path(args.input), Path(args.output))} training rows")


if __name__ == "__main__":
    main()
