from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from bs4 import BeautifulSoup


def _clean_text(value: str) -> str:
    return " ".join(value.split())


def _parse_percent(value: str) -> float | None:
    text = _clean_text(value).replace("%", "")
    if not text or text == "---":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_float(value: str) -> float | None:
    text = _clean_text(value)
    if not text or text == "---":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_lb(value: str) -> int | None:
    text = _clean_text(value)
    match = re.search(r"(\d+)\s*lbs?\.?", text.lower())
    if not match:
        return None
    return int(match.group(1))


def _parse_inches_to_cm(total_inches: int) -> int:
    return int(round(total_inches * 2.54))


def _parse_height_cm(value: str) -> int | None:
    text = _clean_text(value)
    match = re.search(r"(\d+)'\s*(\d+)", text)
    if not match:
        return None
    feet = int(match.group(1))
    inches = int(match.group(2))
    return _parse_inches_to_cm(feet * 12 + inches)


def _parse_reach_cm(value: str) -> int | None:
    text = _clean_text(value)
    match = re.search(r"(\d+)", text)
    if not match:
        return None
    return _parse_inches_to_cm(int(match.group(1)))


def _parse_dob(value: str) -> date | None:
    text = _clean_text(value)
    if not text:
        return None
    for fmt in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _fighter_id_from_url(url: str) -> str | None:
    marker = "/fighter-details/"
    if marker not in url:
        return None
    fighter_id = url.split(marker, 1)[1].split("?", 1)[0].strip("/")
    if not fighter_id:
        return None
    return fighter_id


def parse_fighter_details(html: str, source_url: str | None = None) -> dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")
    fields: dict[str, str] = {}

    for node in soup.select("li.b-list__box-list-item"):
        text = _clean_text(node.get_text(" ", strip=True))
        if ":" not in text:
            continue
        label, raw_value = text.split(":", 1)
        fields[_clean_text(label).lower()] = _clean_text(raw_value)

    fighter_ufcstats_id = _fighter_id_from_url(source_url) if isinstance(source_url, str) else None
    return {
        "ufcstats_id": fighter_ufcstats_id,
        "height_cm": _parse_height_cm(fields.get("height", "")),
        "weight_lb": _parse_lb(fields.get("weight", "")),
        "reach_cm": _parse_reach_cm(fields.get("reach", "")),
        "stance": fields.get("stance") or None,
        "dob": _parse_dob(fields.get("dob", "")),
        "slpm": _parse_float(fields.get("slpm", "")),
        "str_acc_pct": _parse_percent(fields.get("str. acc.", "")),
        "sapm": _parse_float(fields.get("sapm", "")),
        "str_def_pct": _parse_percent(fields.get("str. def", "")),
        "td_avg": _parse_float(fields.get("td avg.", "")),
        "td_acc_pct": _parse_percent(fields.get("td acc.", "")),
        "td_def_pct": _parse_percent(fields.get("td def.", "")),
        "sub_avg": _parse_float(fields.get("sub. avg.", "")),
    }
