from __future__ import annotations

from datetime import date, datetime
from typing import TypedDict

from bs4 import BeautifulSoup
from bs4.element import Tag

COMPLETED_EVENTS_URL = "http://ufcstats.com/statistics/events/completed?page=all"


class CompletedEventEntry(TypedDict):
    event_url: str
    event_date: date | None


def _clean_text(value: str) -> str:
    return " ".join(value.split())


def _parse_event_date(value: str) -> date | None:
    text = _clean_text(value)
    try:
        return datetime.strptime(text, "%B %d, %Y").date()
    except ValueError:
        return None


def extract_completed_event_entries(html: str) -> list[CompletedEventEntry]:
    soup = BeautifulSoup(html, "html.parser")
    entries: list[CompletedEventEntry] = []
    seen: set[str] = set()

    for row in soup.find_all("tr"):
        row_tag = row if isinstance(row, Tag) else None
        if row_tag is None:
            continue

        link = row_tag.find("a", href=True)
        if link is None:
            continue
        href = link.get("href")
        if not isinstance(href, str) or "/event-details/" not in href or href in seen:
            continue

        parsed_date: date | None = None
        cells = row_tag.find_all("td")
        for cell in cells:
            maybe_date = _parse_event_date(cell.get_text(" ", strip=True))
            if maybe_date is not None:
                parsed_date = maybe_date
                break

        seen.add(href)
        entries.append({"event_url": href, "event_date": parsed_date})

    return entries


def extract_event_urls(html: str) -> list[str]:
    return [entry["event_url"] for entry in extract_completed_event_entries(html)]
