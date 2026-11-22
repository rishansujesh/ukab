from __future__ import annotations

import re
from typing import cast

from bs4 import BeautifulSoup
from bs4.element import Tag

_EMPTY_MARKERS = {"", "--", "---", "n/a", "na"}


def _clean_text(value: str) -> str:
    return " ".join(value.split())


def _normalize_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _parse_int(value: str) -> int | None:
    text = _clean_text(value).replace(",", "")
    if text.lower() in _EMPTY_MARKERS:
        return None
    match = re.search(r"-?\d+", text)
    if not match:
        return None
    return int(match.group(0))


def _parse_landed_attempted(value: str) -> tuple[int | None, int | None]:
    text = _clean_text(value).replace(",", "")
    if text.lower() in _EMPTY_MARKERS:
        return None, None

    numbers = re.findall(r"\d+", text)
    if len(numbers) >= 2:
        return int(numbers[0]), int(numbers[1])
    if len(numbers) == 1:
        return int(numbers[0]), None
    return None, None


def _parse_ctrl_seconds(value: str) -> int | None:
    text = _clean_text(value)
    if text.lower() in _EMPTY_MARKERS:
        return None
    match = re.search(r"^(\d+):(\d{2})$", text)
    if not match:
        return _parse_int(text)
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    return minutes * 60 + seconds


def _dedupe_keep_order(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = _clean_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        deduped.append(text)
    return deduped


def _extract_fighters(soup: BeautifulSoup) -> list[str]:
    fighters: list[str] = []

    person_name_nodes = soup.select(".b-fight-details__person-name")
    for node in person_name_nodes:
        text = _clean_text(node.get_text(" ", strip=True))
        if text:
            fighters.append(text)

    if not fighters:
        header_links = soup.select("a.b-fight-details__table-header-link")
        for node in header_links:
            text = _clean_text(node.get_text(" ", strip=True))
            if text:
                fighters.append(text)

    if not fighters:
        for node in soup.find_all("a", href=True):
            href = cast(str, node.get("href"))
            if "/fighter-details/" not in href:
                continue
            text = _clean_text(node.get_text(" ", strip=True))
            if text:
                fighters.append(text)

    return _dedupe_keep_order(fighters)[:2]


def _extract_metadata(soup: BeautifulSoup) -> dict[str, str]:
    metadata: dict[str, str] = {}
    wanted = {"method", "round", "time", "time format", "referee", "details", "result"}

    for node in soup.select(".b-fight-details__text-item, .b-fight-details__text-item_first"):
        text = _clean_text(node.get_text(" ", strip=True))
        if ":" not in text:
            continue
        key_raw, value_raw = text.split(":", 1)
        key = _clean_text(key_raw).lower()
        value = _clean_text(value_raw)
        if key in wanted and value:
            metadata[key] = value

    return metadata


def _stacked_cell_values(cell: Tag) -> list[str]:
    values: list[str] = []
    text_nodes = cell.select("p.b-fight-details__table-text")
    if not text_nodes:
        text_nodes = cell.find_all(["p", "span", "a", "i"])
    for node in text_nodes:
        text = _clean_text(node.get_text(" ", strip=True))
        if text:
            values.append(text)

    if not values:
        text = _clean_text(cell.get_text(" ", strip=True))
        if text:
            values.append(text)

    return values


def _headers_for_table(table: Tag) -> list[str]:
    head = table.find("thead")
    nodes: list[Tag] = []
    if head:
        nodes = [cast(Tag, th) for th in head.find_all("th")]
    if not nodes:
        nodes = [cast(Tag, th) for th in table.find_all("th")]
    return [_clean_text(node.get_text(" ", strip=True)) for node in nodes]


def _header_index(headers: list[str]) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for idx, header in enumerate(headers):
        token = _normalize_header(header)
        if token and token not in lookup:
            lookup[token] = idx
    return lookup


def _value_for_fighter(cells: list[Tag], col_idx: int, fighter_idx: int) -> str:
    if col_idx < 0 or col_idx >= len(cells):
        return ""
    values = _stacked_cell_values(cells[col_idx])
    if not values:
        return ""
    if fighter_idx < len(values):
        return values[fighter_idx]
    return ""


def _best_index(index_map: dict[str, int], candidates: list[str]) -> int:
    for token in candidates:
        idx = index_map.get(token)
        if idx is not None:
            return idx
    return -1


def _parse_paired_stats_rows(
    table: Tag, fighters: list[str], include_rounds: bool
) -> list[dict[str, object]]:
    headers = _headers_for_table(table)
    index_map = _header_index(headers)

    kd_idx = _best_index(index_map, ["kd"])
    sig_idx = _best_index(index_map, ["sigstr", "sigstrikes"])
    total_idx = _best_index(index_map, ["totalstr", "totalstrikes"])
    td_idx = _best_index(index_map, ["td", "takedowns"])
    sub_idx = _best_index(index_map, ["subatt", "sub"])
    rev_idx = _best_index(index_map, ["rev", "reversals"])
    ctrl_idx = _best_index(index_map, ["ctrl", "controltime"])
    if all(idx < 0 for idx in [kd_idx, sig_idx, total_idx, td_idx, sub_idx, rev_idx, ctrl_idx]):
        return []

    tbody = table.find("tbody")
    row_nodes = tbody.find_all("tr") if tbody else table.find_all("tr")
    parsed_rows: list[dict[str, object]] = []

    for row_idx, row_node in enumerate(row_nodes):
        cells = [cast(Tag, td) for td in row_node.find_all("td")]
        if not cells:
            continue

        for fighter_idx in range(2):
            row: dict[str, object] = {}
            if fighter_idx < len(fighters):
                row["fighter_name"] = fighters[fighter_idx]

            if include_rounds:
                row["round_num"] = row_idx + 1

            row["kd"] = _parse_int(_value_for_fighter(cells, kd_idx, fighter_idx))
            sig_landed, sig_attempted = _parse_landed_attempted(
                _value_for_fighter(cells, sig_idx, fighter_idx)
            )
            row["sig_str_landed"] = sig_landed
            row["sig_str_attempted"] = sig_attempted

            total_landed, total_attempted = _parse_landed_attempted(
                _value_for_fighter(cells, total_idx, fighter_idx)
            )
            row["total_str_landed"] = total_landed
            row["total_str_attempted"] = total_attempted

            td_landed, td_attempted = _parse_landed_attempted(
                _value_for_fighter(cells, td_idx, fighter_idx)
            )
            row["td_landed"] = td_landed
            row["td_attempted"] = td_attempted

            row["sub_attempts"] = _parse_int(_value_for_fighter(cells, sub_idx, fighter_idx))
            row["reversals"] = _parse_int(_value_for_fighter(cells, rev_idx, fighter_idx))
            row["ctrl_seconds"] = _parse_ctrl_seconds(
                _value_for_fighter(cells, ctrl_idx, fighter_idx)
            )

            has_any_stat = any(
                row.get(field) is not None
                for field in [
                    "kd",
                    "sig_str_landed",
                    "sig_str_attempted",
                    "total_str_landed",
                    "total_str_attempted",
                    "td_landed",
                    "td_attempted",
                    "sub_attempts",
                    "reversals",
                    "ctrl_seconds",
                ]
            )
            if not has_any_stat:
                continue

            parsed_rows.append(row)

    return parsed_rows


def _parse_round_breakdown_rows(
    table: Tag, fighters: list[str]
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    headers = _headers_for_table(table)
    index_map = _header_index(headers)

    head_idx = _best_index(index_map, ["head"])
    body_idx = _best_index(index_map, ["body"])
    leg_idx = _best_index(index_map, ["leg"])

    distance_idx = _best_index(index_map, ["distance", "dist"])
    clinch_idx = _best_index(index_map, ["clinch"])
    ground_idx = _best_index(index_map, ["ground"])

    if any(idx < 0 for idx in [head_idx, body_idx, leg_idx]):
        return [], []
    if any(idx < 0 for idx in [distance_idx, clinch_idx, ground_idx]):
        return [], []

    tbody = table.find("tbody")
    row_nodes = tbody.find_all("tr") if tbody else table.find_all("tr")

    by_target_round: list[dict[str, object]] = []
    by_position_round: list[dict[str, object]] = []

    for row_idx, row_node in enumerate(row_nodes):
        cells = [cast(Tag, td) for td in row_node.find_all("td")]
        if not cells:
            continue

        for fighter_idx in range(2):
            round_num = row_idx + 1
            target_row: dict[str, object] = {"round_num": round_num}
            position_row: dict[str, object] = {"round_num": round_num}
            if fighter_idx < len(fighters):
                fighter_name = fighters[fighter_idx]
                target_row["fighter_name"] = fighter_name
                position_row["fighter_name"] = fighter_name

            head_landed, head_attempted = _parse_landed_attempted(
                _value_for_fighter(cells, head_idx, fighter_idx)
            )
            body_landed, body_attempted = _parse_landed_attempted(
                _value_for_fighter(cells, body_idx, fighter_idx)
            )
            leg_landed, leg_attempted = _parse_landed_attempted(
                _value_for_fighter(cells, leg_idx, fighter_idx)
            )
            target_row["head_landed"] = head_landed
            target_row["head_attempted"] = head_attempted
            target_row["body_landed"] = body_landed
            target_row["body_attempted"] = body_attempted
            target_row["leg_landed"] = leg_landed
            target_row["leg_attempted"] = leg_attempted

            distance_landed, distance_attempted = _parse_landed_attempted(
                _value_for_fighter(cells, distance_idx, fighter_idx)
            )
            clinch_landed, clinch_attempted = _parse_landed_attempted(
                _value_for_fighter(cells, clinch_idx, fighter_idx)
            )
            ground_landed, ground_attempted = _parse_landed_attempted(
                _value_for_fighter(cells, ground_idx, fighter_idx)
            )
            position_row["distance_landed"] = distance_landed
            position_row["distance_attempted"] = distance_attempted
            position_row["clinch_landed"] = clinch_landed
            position_row["clinch_attempted"] = clinch_attempted
            position_row["ground_landed"] = ground_landed
            position_row["ground_attempted"] = ground_attempted

            has_target_stats = any(
                target_row.get(field) is not None
                for field in [
                    "head_landed",
                    "head_attempted",
                    "body_landed",
                    "body_attempted",
                    "leg_landed",
                    "leg_attempted",
                ]
            )
            has_position_stats = any(
                position_row.get(field) is not None
                for field in [
                    "distance_landed",
                    "distance_attempted",
                    "clinch_landed",
                    "clinch_attempted",
                    "ground_landed",
                    "ground_attempted",
                ]
            )

            if has_target_stats:
                by_target_round.append(target_row)
            if has_position_stats:
                by_position_round.append(position_row)

    return by_target_round, by_position_round


def parse_fight_details(html: str) -> dict[str, object]:
    soup = BeautifulSoup(html, "html.parser")
    fighters = _extract_fighters(soup)

    totals: list[dict[str, object]] = []
    rounds: list[dict[str, object]] = []
    by_target_round: list[dict[str, object]] = []
    by_position_round: list[dict[str, object]] = []
    todos: list[str] = []

    for table in soup.find_all("table"):
        table_tag = cast(Tag, table)
        class_attr = table_tag.get("class")
        table_classes = set(class_attr) if isinstance(class_attr, list) else set()

        header_set: set[str] = set()
        for text in _headers_for_table(table_tag):
            normalized = _normalize_header(text)
            if normalized:
                header_set.add(normalized)

        kd_headers = {"fighter", "kd", "sigstr", "totalstr", "td", "subatt", "rev", "ctrl"}
        has_kd_totals_headers = kd_headers.issubset(header_set)
        has_breakdown_headers = {
            "fighter",
            "head",
            "body",
            "leg",
            "clinch",
            "ground",
        }.issubset(header_set) and bool({"distance", "dist"} & header_set)

        is_round_table = "js-fight-table" in table_classes

        if has_kd_totals_headers and not is_round_table:
            totals = _parse_paired_stats_rows(table_tag, fighters, include_rounds=False)
        elif has_kd_totals_headers and is_round_table:
            rounds = _parse_paired_stats_rows(table_tag, fighters, include_rounds=True)
        elif has_breakdown_headers and is_round_table:
            by_target_round, by_position_round = _parse_round_breakdown_rows(table_tag, fighters)

    if not rounds:
        # TODO(2B): implement alternative round-table discovery for UFCStats variants if needed.
        todos.append("Round-by-round KD/SIG/TD table not detected on this page variant.")
    if not by_target_round or not by_position_round:
        todos.append("Round-by-round sig-strike breakdown table not detected on this page variant.")

    parsed: dict[str, object] = {
        "fighters": fighters,
        "totals": totals,
        "rounds": rounds,
        "by_target_round": by_target_round,
        "by_position_round": by_position_round,
    }
    if todos:
        parsed["todos"] = todos

    metadata = _extract_metadata(soup)
    if metadata:
        parsed["metadata"] = metadata

    return parsed
