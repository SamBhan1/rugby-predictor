"""Export public Goff Rugby Report match listings to CSV.

This is a read-only, rate-limited listing scraper. It does not bypass access
controls or request private data. The source page currently exposes public
pagination and match cards at /matches.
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
from urllib.request import Request, urlopen


BASE_URL = "https://goffrugbyreport.com"
MATCHES_URL = f"{BASE_URL}/matches"
DATE_RE = re.compile(r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\s*(?:AM|PM)?\b", re.IGNORECASE)
STATUS_RE = re.compile(r"\b(FINAL|CANCELED|CANCELLED|POSTPONED|FORFEIT|ABANDONED|SUSPENDED)\b", re.IGNORECASE)


def clean(value: str) -> str:
    return " ".join(value.split())


class MatchParser(HTMLParser):
    """Parse the public .game-row cards without depending on a JS runtime."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.match: dict[str, object] | None = None
        self.match_depth: int | None = None
        self.side: str | None = None
        self.side_depth: int | None = None
        self.capture_key: str | None = None
        self.capture_depth: int | None = None
        self.capture_parts: list[str] = []
        self.meta_depth: int | None = None
        self.meta_parts: list[str] = []
        self.matches: list[dict[str, object]] = []

    @staticmethod
    def classes(attrs: list[tuple[str, str | None]]) -> set[str]:
        value = dict(attrs).get("class") or ""
        return set(value.split())

    def _finish_match(self) -> None:
        if self.match is not None and self.match.get("match_url"):
            self.matches.append(self.match)
        self.match = None
        self.match_depth = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.depth += 1
        classes = self.classes(attrs)
        attr_map = dict(attrs)

        if tag == "div" and "game-row" in classes:
            self._finish_match()
            self.match = {"match_url": "", "away_team": "", "away_score": "", "home_team": "", "home_score": ""}
            self.match_depth = self.depth
            self.side = None
            self.side_depth = None
            self.meta_depth = None
            self.meta_parts = []
            return

        if self.match is None:
            return

        if tag == "a" and "stretched-link" in classes:
            self.match["match_url"] = urljoin(BASE_URL, attr_map.get("href") or "")

        if tag == "div" and "team--away" in classes:
            self.side = "away"
            self.side_depth = self.depth
        elif tag == "div" and "team--home" in classes:
            self.side = "home"
            self.side_depth = self.depth

        if tag == "div" and "team__name" in classes and self.side:
            self.capture_key = f"{self.side}_team"
            self.capture_depth = self.depth
            self.capture_parts = []
        elif tag == "div" and "team__score" in classes and self.side:
            self.capture_key = f"{self.side}_score"
            self.capture_depth = self.depth
            self.capture_parts = []

        if tag == "div" and "meta" in classes:
            self.meta_depth = self.depth
            self.meta_parts = []

    def handle_endtag(self, tag: str) -> None:
        if self.match is not None:
            if self.capture_key and self.capture_depth == self.depth:
                self.match[self.capture_key] = clean(" ".join(self.capture_parts))
                self.capture_key = None
                self.capture_depth = None
                self.capture_parts = []

            if self.side_depth == self.depth and tag == "div":
                self.side = None
                self.side_depth = None

            if self.meta_depth == self.depth and tag == "div":
                self.match["meta"] = clean(" ".join(self.meta_parts))
                self.meta_depth = None
                self.meta_parts = []

        self.depth = max(0, self.depth - 1)

    def handle_data(self, data: str) -> None:
        if self.match is None:
            return
        if self.capture_key:
            self.capture_parts.append(data)
        if self.meta_depth is not None:
            self.meta_parts.append(data)

    def close(self) -> None:
        super().close()
        self._finish_match()


def fetch(url: str) -> str:
    request = Request(
        url,
        headers={
            "User-Agent": "AgentShield public match-list exporter/1.0",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")


def last_page_index(html: str) -> int:
    pages = [int(value) for value in re.findall(r"[?&]page=(\d+)", html)]
    return max(pages, default=0)


def normalize_match(row: dict[str, object], page: int, scraped_at: str) -> dict[str, str]:
    meta = str(row.get("meta", ""))
    status_match = STATUS_RE.search(meta)
    date_match = DATE_RE.search(meta)
    time_match = TIME_RE.search(meta)
    status = status_match.group(1).upper() if status_match else ("SCHEDULED" if time_match else "UNKNOWN")

    def score(value: object) -> str:
        value = clean(str(value or ""))
        return "" if value in {"", "—", "-", "�"} else value

    return {
        "match_date": date_match.group(0) if date_match else "",
        "match_time": time_match.group(0) if time_match else "",
        "status": status,
        "away_team": clean(str(row.get("away_team", ""))),
        "away_score": score(row.get("away_score")),
        "home_team": clean(str(row.get("home_team", ""))),
        "home_score": score(row.get("home_score")),
        "watch_available": "yes" if "WATCH" in meta.upper() else "no",
        "match_url": str(row.get("match_url", "")),
        "source_page": str(page),
        "source_url": MATCHES_URL if page == 1 else f"{MATCHES_URL}?page={page - 1}",
        "scraped_at_utc": scraped_at,
    }


def scrape(delay_seconds: float, workers: int) -> list[dict[str, str]]:
    first_html = fetch(MATCHES_URL)
    last_index = last_page_index(first_html)
    pages_by_index = {0: first_html}

    def fetch_page(index: int) -> tuple[int, str]:
        time.sleep(delay_seconds)
        return index, fetch(f"{MATCHES_URL}?page={index}")

    with ThreadPoolExecutor(max_workers=max(1, min(workers, 4))) as executor:
        futures = [executor.submit(fetch_page, index) for index in range(1, last_index + 1)]
        for future in as_completed(futures):
            index, html = future.result()
            pages_by_index[index] = html

    scraped_at = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for page_index in sorted(pages_by_index):
        page_number = page_index + 1
        html = pages_by_index[page_index]
        parser = MatchParser()
        parser.feed(html)
        for raw in parser.matches:
            row = normalize_match(raw, page_number, scraped_at)
            key = row["match_url"] or "|".join(row[field] for field in ("match_date", "away_team", "home_team"))
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Export public Goff Rugby Report matches to CSV.")
    parser.add_argument("--output", default="project-docs/goff-rugby-matches.csv")
    parser.add_argument("--delay", type=float, default=0.35, help="Seconds between page requests")
    parser.add_argument("--workers", type=int, default=3, help="Maximum concurrent page requests, capped at 4")
    args = parser.parse_args()

    rows = scrape(max(0.0, args.delay), max(1, args.workers))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "match_date",
        "match_time",
        "status",
        "away_team",
        "away_score",
        "home_team",
        "home_score",
        "watch_available",
        "match_url",
        "source_page",
        "source_url",
        "scraped_at_utc",
    ]
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} matches to {output}")


if __name__ == "__main__":
    main()
