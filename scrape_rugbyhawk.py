"""Export public RugbyHawk college rankings and team match histories.

This is a read-only, rate-limited importer for the public Division 1 College
Rugby pages. It uses only pages linked from the public rankings page, does not
attempt to bypass access controls, and preserves the source URL for audit.
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE_URL = "https://rugbyhawk.com"
RANKINGS_URL = f"{BASE_URL}/index.html"
DATE_RE = re.compile(r"^[A-Z][a-z]{2} \d{1,2}, \d{4}$")


def clean(value: str) -> str:
    return " ".join(value.split())


class TableParser(HTMLParser):
    """Collect table rows while retaining links and plain cell text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_row = False
        self.in_cell = False
        self.cell_parts: list[str] = []
        self.cell_links: list[tuple[str, str]] = []
        self.row_cells: list[str] = []
        self.row_links: list[list[tuple[str, str]]] = []
        self.rows: list[tuple[list[str], list[list[tuple[str, str]]]]] = []
        self.current_href: str | None = None
        self.current_link_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.in_row = True
            self.row_cells = []
            self.row_links = []
        elif self.in_row and tag in {"td", "th"}:
            self.in_cell = True
            self.cell_parts = []
            self.cell_links = []
        elif self.in_cell and tag == "a":
            self.current_href = dict(attrs).get("href") or ""
            self.current_link_parts = []

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.cell_parts.append(data)
            if self.current_href is not None:
                self.current_link_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self.in_cell and tag == "a" and self.current_href is not None:
            self.cell_links.append((clean(self.current_href), clean(" ".join(self.current_link_parts))))
            self.current_href = None
            self.current_link_parts = []
        elif self.in_cell and tag in {"td", "th"}:
            self.row_cells.append(clean(" ".join(self.cell_parts)))
            self.row_links.append(self.cell_links)
            self.in_cell = False
        elif self.in_row and tag == "tr":
            if self.row_cells:
                self.rows.append((self.row_cells, self.row_links))
            self.in_row = False


def fetch(url: str, retries: int = 1) -> str:
    request = Request(
        url,
        headers={
            "User-Agent": "AgentShield public RugbyHawk importer/1.0",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=20) as response:
                return response.read().decode("utf-8", errors="replace")
        except (HTTPError, URLError):
            if attempt >= retries:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def parse_rankings(html: str) -> list[dict[str, str]]:
    parser = TableParser()
    parser.feed(html)
    rankings: list[dict[str, str]] = []
    for cells, links in parser.rows:
        if len(cells) != 6 or not cells[0].isdigit() or not links[2]:
            continue
        href, linked_name = links[2][0]
        record = cells[3].split("-")
        if len(record) != 3 or not all(item.isdigit() for item in record):
            continue
        rankings.append({
            "rank": cells[0],
            "movement_7d": cells[1],
            "team": linked_name or cells[2],
            "team_url": urljoin(BASE_URL, href),
            "wins": record[0],
            "losses": record[1],
            "draws": record[2],
            "elo": cells[4],
            "pwr": cells[5],
        })
    return rankings


def parse_team_matches(html: str, source_url: str, team: str) -> list[dict[str, str]]:
    parser = TableParser()
    parser.feed(html)
    matches: list[dict[str, str]] = []
    for cells, links in parser.rows:
        if len(cells) < 10 or not DATE_RE.fullmatch(cells[0]):
            continue
        if not cells[3] or not cells[7] or not cells[4].isdigit() or not cells[6].isdigit():
            continue
        neutral = cells[10].strip().lower() in {"yes", "true", "neutral"} if len(cells) > 10 else False
        try:
            home_elo_post = float(cells[1])
            home_elo_change = float(cells[2].replace("+", ""))
            away_elo_post = float(cells[9])
            away_elo_change = float(cells[8].replace("+", ""))
        except (ValueError, IndexError):
            home_elo_post = home_elo_change = away_elo_post = away_elo_change = ""
        home_link = links[3][0][0] if len(links) > 3 and links[3] else ""
        away_link = links[7][0][0] if len(links) > 7 and links[7] else ""
        matches.append({
            "match_date": datetime.strptime(cells[0], "%b %d, %Y").date().isoformat(),
            "home_team": cells[3],
            "home_score": cells[4],
            "away_score": cells[6],
            "away_team": cells[7],
            "neutral": "yes" if neutral else "no",
            "home_team_url": urljoin(BASE_URL, home_link) if home_link else "",
            "away_team_url": urljoin(BASE_URL, away_link) if away_link else "",
            "home_elo_pre": str(round(home_elo_post - home_elo_change, 3)) if home_elo_post != "" else "",
            "away_elo_pre": str(round(away_elo_post - away_elo_change, 3)) if away_elo_post != "" else "",
            "source_team": team,
            "source_url": source_url,
        })
    return matches


def scrape(delay_seconds: float, workers: int, max_teams: int = 50) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    rankings = parse_rankings(fetch(RANKINGS_URL))
    selected = rankings[:max_teams] if max_teams else rankings

    def fetch_team(item: dict[str, str]) -> tuple[str, list[dict[str, str]], str]:
        time.sleep(delay_seconds)
        try:
            return item["team"], parse_team_matches(fetch(item["team_url"]), item["team_url"], item["team"]), ""
        except (HTTPError, URLError, TimeoutError) as error:
            return item["team"], [], f"{type(error).__name__}: {error}"

    matches: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 3))) as executor:
        futures = [executor.submit(fetch_team, item) for item in selected]
        for future in as_completed(futures):
            team, team_matches, error = future.result()
            matches.extend(team_matches)
            if error:
                skipped.append({"team": team, "error": error})

    unique: dict[tuple[str, str, str, str, str], dict[str, str]] = {}
    for match in matches:
        key = (match["match_date"], match["home_team"], match["away_team"], match["home_score"], match["away_score"])
        unique.setdefault(key, match)
    scraped_at = datetime.now(timezone.utc).isoformat()
    for row in unique.values():
        row["scraped_at_utc"] = scraped_at
    return sorted(unique.values(), key=lambda row: (row["match_date"], row["home_team"], row["away_team"])), selected, skipped


def write_csv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export public RugbyHawk college rankings and team histories.")
    parser.add_argument("--matches-output", default="project-docs/rugbyhawk-matches.csv")
    parser.add_argument("--rankings-output", default="project-docs/rugbyhawk-rankings.csv")
    parser.add_argument("--skipped-output", default="project-docs/rugbyhawk-skipped.csv")
    parser.add_argument("--delay", type=float, default=0.35, help="Seconds before each team-page request")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent requests, capped at 3")
    parser.add_argument("--max-teams", type=int, default=50, help="Number of ranked teams to fetch; 0 fetches every ranked team")
    args = parser.parse_args()

    matches, rankings, skipped = scrape(max(0.0, args.delay), max(1, args.workers), max(0, args.max_teams))
    write_csv(Path(args.matches_output), matches, [
        "match_date", "home_team", "home_score", "away_score", "away_team", "neutral", "home_team_url", "away_team_url", "home_elo_pre", "away_elo_pre",
        "source_team", "source_url", "scraped_at_utc",
    ])
    write_csv(Path(args.rankings_output), rankings, [
        "rank", "movement_7d", "team", "team_url", "wins", "losses", "draws", "elo", "pwr",
    ])
    write_csv(Path(args.skipped_output), skipped, ["team", "error"])
    print(f"Wrote {len(matches)} unique matches, {len(rankings)} rankings, and {len(skipped)} skipped-team records")


if __name__ == "__main__":
    main()
