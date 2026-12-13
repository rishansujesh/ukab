from __future__ import annotations

import re
from datetime import date, datetime
from typing import TypedDict
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from bs4.element import Tag


class ParsedEventFight(TypedDict):
    fight_url: str
    fight_ufcstats_id: str
    fighter_a_name: str
    fighter_b_name: str
    weight_class: str | None
    is_title_fight: bool


class ParsedEventDetails(TypedDict):
    event_name: str | None
    event_date: date | None
    location: str | None
    fights: list[ParsedEventFight]


def _clean_text(value: str) -> str:
    return " ".join(value.split())


def _normalize_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _parse_event_date(value: str) -> date | None:
    text = _clean_text(value)
    try:
        return datetime.strptime(text, "%B %d, %Y").date()
    except ValueError:
        return None


def _fight_id_from_url(url: str) -> str | None:
    marker = "/fight-details/"
    if marker not in url:
        return None
    fight_id = url.split(marker, 1)[1].split("?", 1)[0].strip("/")
    if not fight_id:
        return None
    return fight_id


def _extract_event_name(soup: BeautifulSoup) -> str | None:
    for selector in ["span.b-content__title-highlight", "h2.b-content__title"]:
        node = soup.select_one(selector)
        if node is None:
            continue
        text = _clean_text(node.get_text(" ", strip=True))
        if text:
            return text
    return None


def _extract_date_location(soup: BeautifulSoup) -> tuple[date | None, str | None]:
    parsed_date: date | None = None
    location: str | None = None

    for node in soup.select("li.b-list__box-list-item"):
        text = _clean_text(node.get_text(" ", strip=True))
        lower = text.lower()
        if lower.startswith("date:"):
            parsed_date = _parse_event_date(text.split(":", 1)[1])
        elif lower.startswith("location:"):
            loc = _clean_text(text.split(":", 1)[1])
            location = loc if loc else None

    return parsed_date, location


def _row_fighter_names(row: Tag) -> tuple[str | None, str | None]:
    fighter_names: list[str] = []
    for link in row.find_all("a", href=True):
        href = link.get("href")
        if not isinstance(href, str) or "/fighter-details/" not in href:
            continue
        name = _clean_text(link.get_text(" ", strip=True))
        if name:
            fighter_names.append(name)

    deduped: list[str] = []
    seen: set[str] = set()
    for name in fighter_names:
        if name in seen:
            continue
        seen.add(name)
        deduped.append(name)

    if len(deduped) < 2:
        return None, None
    return deduped[0], deduped[1]


def parse_event_details(html: str) -> ParsedEventDetails:
    soup = BeautifulSoup(html, "html.parser")
    event_name = _extract_event_name(soup)
    event_date, location = _extract_date_location(soup)

    fights: list[ParsedEventFight] = []
    tables = soup.find_all("table")
    for table in tables:
        table_tag = table if isinstance(table, Tag) else None
        if table_tag is None:
            continue

        headers = [
            _normalize_header(th.get_text(" ", strip=True)) for th in table_tag.find_all("th")
        ]
        if "fighter" not in headers:
            continue

        weight_idx = -1
        for idx, header in enumerate(headers):
            if header == "weightclass":
                weight_idx = idx
                break

        tbody = table_tag.find("tbody")
        rows = tbody.find_all("tr") if tbody is not None else table_tag.find_all("tr")
        for row in rows:
            row_tag = row if isinstance(row, Tag) else None
            if row_tag is None:
                continue

            row_link = row_tag.get("data-link") or row_tag.get("data-href")
            if not isinstance(row_link, str):
                continue
            if "/fight-details/" not in row_link:
                continue

            fight_ufcstats_id = _fight_id_from_url(row_link)
            if fight_ufcstats_id is None:
                continue

            fighter_a_name, fighter_b_name = _row_fighter_names(row_tag)
            if fighter_a_name is None or fighter_b_name is None:
                continue

            cells = row_tag.find_all("td")
            weight_class: str | None = None
            if weight_idx >= 0 and weight_idx < len(cells):
                text = _clean_text(cells[weight_idx].get_text(" ", strip=True))
                weight_class = text or None

            title_badge = (
                cells[weight_idx].select_one("img[alt*='Title' i]")
                if 0 <= weight_idx < len(cells)
                else None
            )
            is_title_fight = bool(title_badge or (weight_class and "title" in weight_class.lower()))
            fights.append(
                {
                    "fight_url": urljoin("http://ufcstats.com/", row_link),
                    "fight_ufcstats_id": fight_ufcstats_id,
                    "fighter_a_name": fighter_a_name,
                    "fighter_b_name": fighter_b_name,
                    "weight_class": weight_class,
                    "is_title_fight": is_title_fight,
                }
            )

    return {
        "event_name": event_name,
        "event_date": event_date,
        "location": location,
        "fights": fights,
    }
