from __future__ import annotations

import re
from typing import Any

from bs4 import BeautifulSoup


def _clean_text(value: str) -> str:
    return " ".join(value.split())


def _parse_round(value: str | None) -> int | None:
    if not value:
        return None
    match = re.search(r"\d+", value)
    if not match:
        return None
    return int(match.group(0))


def _parse_time_seconds(value: str | None) -> int | None:
    if not value:
        return None
    text = _clean_text(value)
    match = re.fullmatch(r"(\d+):(\d{2})", text)
    if not match:
        return None
    return int(match.group(1)) * 60 + int(match.group(2))


def _normalize_method(value: str | None) -> str | None:
    if not value:
        return None
    text = _clean_text(value)
    lower = text.lower()
    if "ko/tko" in lower:
        return "KO/TKO"
    if "submission" in lower:
        return "SUB"
    if "decision - unanimous" in lower:
        return "U-DEC"
    if "decision - split" in lower:
        return "S-DEC"
    if "decision - majority" in lower:
        return "M-DEC"
    if lower.startswith("dq"):
        return "DQ"
    return text


def _status_code(status_text: str, status_classes: list[str]) -> str:
    text = status_text.upper()
    if text in {"W", "L", "D"}:
        return text

    class_blob = " ".join(status_classes).lower()
    if "style_green" in class_blob:
        return "W"
    if "style_gray" in class_blob:
        return "L"
    if "style_blue" in class_blob or "style_draw" in class_blob:
        return "D"
    return text


def parse_fight_result_details(html: str) -> dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")

    fighters: list[str] = []
    statuses: list[str] = []
    for person in soup.select(".b-fight-details__person"):
        status_node = person.select_one(".b-fight-details__person-status")
        name_node = person.select_one(".b-fight-details__person-name")
        status = _clean_text(status_node.get_text(" ", strip=True)) if status_node else ""
        status_classes_raw = status_node.get("class") if status_node else None
        status_classes: list[str] = (
            status_classes_raw if isinstance(status_classes_raw, list) else []
        )
        status_code = _status_code(status, status_classes)
        name = _clean_text(name_node.get_text(" ", strip=True)) if name_node else ""
        if name:
            fighters.append(name)
            statuses.append(status_code)

    winner_name: str | None = None
    for idx, status in enumerate(statuses):
        if status == "W" and idx < len(fighters):
            winner_name = fighters[idx]
            break

    metadata: dict[str, str] = {}
    for node in soup.select(".b-fight-details__text-item, .b-fight-details__text-item_first"):
        text = _clean_text(node.get_text(" ", strip=True))
        if ":" not in text:
            continue
        key_raw, value_raw = text.split(":", 1)
        key = _clean_text(key_raw).lower()
        value = _clean_text(value_raw)
        if value:
            metadata[key] = value

    method_raw = metadata.get("method")
    round_raw = metadata.get("round")
    time_raw = metadata.get("time")

    return {
        "winner_name": winner_name,
        "method": _normalize_method(method_raw),
        "method_raw": method_raw,
        "round_ended": _parse_round(round_raw),
        "time_ended_seconds": _parse_time_seconds(time_raw),
        "time_format": metadata.get("time format"),
        "referee": metadata.get("referee"),
        "details": metadata.get("details"),
    }
