"""UFCStats fight data and Kalshi market quotes."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx
from bs4 import BeautifulSoup
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from ukab.app.core.sa_db import get_engine
from ukab.app.services.http_client import fetch_url
from ukab.app.services.ufcstats_parse_event_details import parse_event_details
from ukab.app.services.ufcstats_parse_fight import parse_fight_details
from ukab.app.services.ufcstats_parse_fight_result import parse_fight_result_details

UFCSTATS = "https://www.ufcstats.com"
UPCOMING = "/statistics/events/upcoming"
COMPLETED = "/statistics/events/completed"
KALSHI = "https://external-api.kalshi.com/trade-api/v2"
EASTERN = ZoneInfo("America/New_York")
ALIASES = {
    "alexsandrosilvapereira": "alexpereira",
    "bobbygreen": "kinggreen",
    "brandoncarrillomoreno": "brandonmoreno",
    "christopherewert": "chrisewert",
    "christophernicolaspadilla": "chrispadilla",
    "roqueconceicaomoreirajunior": "roqueconceicao",
    "christianleroyduncan": "christianduncan",
    "abusupiyanmagomedov": "abusmagomedov",
    "alessandrocostadossantos": "alessandrocosta",
    "alexvolkanovski": "alexandervolkanovski",
}
STATS = (
    "kd",
    "sig_str_landed",
    "sig_str_attempted",
    "td_landed",
    "td_attempted",
    "sub_attempts",
    "ctrl_seconds",
)
Row = dict[str, Any]


class FeedError(RuntimeError):
    """A public source was unavailable or omitted information required for the action."""


def normalized(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name.casefold()).encode("ascii", "ignore").decode()
    value = re.sub(r"[^a-z0-9]", "", ascii_name)
    return ALIASES.get(value, value)


def timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def source_id(url: str, kind: str) -> str | None:
    value = urlparse(url)
    if value.hostname not in {None, "ufcstats.com", "www.ufcstats.com"}:
        return None
    match = re.fullmatch(rf"/{kind}-details/([0-9a-f]{{16}})/?", value.path)
    return match[1] if match else None


def card_entries(html: str, kind: str) -> list[Row]:
    entries = []
    for row in BeautifulSoup(html, "html.parser").select("tr"):
        link = row.select_one("a[href*='/event-details/']")
        if link is None:
            continue
        event = source_id(str(link.get("href")), "event")
        raw_date = row.select_one(".b-statistics__date")
        cells = row.find_all("td")
        if not event or raw_date is None or len(cells) < 2:
            continue
        try:
            day = datetime.strptime(raw_date.get_text(strip=True), "%B %d, %Y").date()
        except ValueError:
            continue
        entries.append(
            {
                "id": event,
                "name": link.get_text(" ", strip=True),
                "day": day.isoformat(),
                "venue": cells[1].get_text(" ", strip=True),
                "state": "scheduled" if kind == UPCOMING else "results",
                "fights": [],
                "source_url": f"{UFCSTATS}/event-details/{event}",
            }
        )
    return entries


def card_details(html: str, card: Row) -> Row:
    parsed = parse_event_details(html)
    if parsed["event_date"] is None or not parsed["fights"]:
        raise FeedError("UFCStats has not published a usable bout table for this card.")
    if parsed["event_date"].isoformat() != card["day"]:
        raise FeedError("The UFCStats event date changed. Refresh the event list.")
    fights = []
    parsed_by_id = {x["fight_ufcstats_id"]: x for x in parsed["fights"]}
    for row in BeautifulSoup(html, "html.parser").select("tr[data-link], tr[data-href]"):
        fid = source_id(str(row.get("data-link") or row.get("data-href")), "fight")
        if fid not in parsed_by_id:
            continue
        links = row.select("a[href*='/fighter-details/']")
        pairs = [
            {
                "id": source_id(str(link.get("href")), "fighter"),
                "name": link.get_text(" ", strip=True),
            }
            for link in links
        ]
        if (
            len(pairs) != 2
            or any(p["id"] is None for p in pairs)
            or pairs[0]["id"] == pairs[1]["id"]
        ):
            continue
        cells = row.find_all("td")
        if len(cells) < 10:
            continue
        info = parsed_by_id[fid]
        method = cells[7].get_text(" ", strip=True)
        period, clock = cells[8].get_text(strip=True), cells[9].get_text(strip=True)
        finished = bool(method and period.isdecimal() and re.fullmatch(r"\d+:[0-5]\d", clock))
        markers = [x.get_text(strip=True).upper() for x in cells[0].select(".b-flag__text")]
        markers = ["W" if result == "WIN" else result for result in markers]
        winner = None
        if finished and markers.count("W") == 1 and markers.index("W") < 2:
            winner = pairs[markers.index("W")]["id"]
        pairs.sort(key=lambda p: (normalized(p["name"]), p["id"]))
        title = info["is_title_fight"] or bool(cells[6].select_one("img[alt*='Title' i]"))
        fights.append(
            {
                "id": fid,
                "event_id": card["id"],
                "day": card["day"],
                "fighters": pairs,
                "division": info["weight_class"] or "Unlisted division",
                "title": title,
                "state": "post" if finished else "pre",
                "winner": winner,
                "detail": f"{method} · R{period} {clock}" if finished else "",
                "source_url": f"{UFCSTATS}/fight-details/{fid}",
            }
        )
    if not fights:
        raise FeedError("UFCStats has not published a usable bout table for this card.")
    return {
        **card,
        "name": parsed["event_name"] or card["name"],
        "fights": fights,
        "state": "completed"
        if all(f["state"] == "post" for f in fights)
        else ("in_progress" if any(f["state"] == "post" for f in fights) else "scheduled"),
    }


def local_cards(start: date, end: date) -> list[Row]:
    try:
        with get_engine().connect() as connection:
            rows = (
                connection.execute(
                    text("""
                SELECT e.ufcstats_id AS event, e.name, e.event_date, e.location,
                       b.ufcstats_id AS fight, b.weight_class, b.is_title_fight,
                       b.method, b.round_ended, b.time_ended_seconds, b.winner_fighter_id,
                       a.id AS a_db, a.ufcstats_id AS a_id, a.full_name AS a_name,
                       z.id AS b_db, z.ufcstats_id AS b_id, z.full_name AS b_name
                FROM events e JOIN bouts b ON e.id=b.event_id
                JOIN fighters a ON b.fighter_a_id=a.id JOIN fighters z ON b.fighter_b_id=z.id
                WHERE e.event_date BETWEEN :start AND :end
                  AND e.ufcstats_id IS NOT NULL AND b.ufcstats_id IS NOT NULL
                ORDER BY e.event_date, b.id
            """),
                    {"start": start, "end": end},
                )
                .mappings()
                .all()
            )
    except (SQLAlchemyError, RuntimeError):
        return []
    cards: dict[str, Row] = {}
    for row in rows:
        event, f = row["event"], row["fight"]
        day = row["event_date"].isoformat()
        card = cards.setdefault(
            event,
            {
                "id": event,
                "name": row["name"],
                "day": day,
                "venue": row["location"],
                "source_url": f"{UFCSTATS}/event-details/{event}",
                "fights": [],
                "state": "results",
            },
        )
        fighters = [
            {
                "id": row[f"{k}_id"] or f"local-{row[f'{k}_db']}",
                "name": row[f"{k}_name"],
                "db_id": row[f"{k}_db"],
            }
            for k in ("a", "b")
        ]
        fighters.sort(key=lambda fighter: (normalized(fighter["name"]), fighter["id"]))
        winner = next((p["id"] for p in fighters if p["db_id"] == row["winner_fighter_id"]), None)
        finished = bool(
            row["method"] and row["round_ended"] and row["time_ended_seconds"] is not None
        )
        card["fights"].append(
            {
                "id": f,
                "event_id": event,
                "day": day,
                "fighters": fighters,
                "division": row["weight_class"] or "Unlisted division",
                "title": row["is_title_fight"],
                "state": "post" if finished else "pre",
                "winner": winner,
                "detail": row["method"] or "",
                "source_url": f"{UFCSTATS}/fight-details/{f}",
            }
        )
    for card in cards.values():
        card["state"] = (
            "completed" if all(f["state"] == "post" for f in card["fights"]) else "scheduled"
        )
    return list(cards.values())


class UFCStats:
    """Fetch UFCStats HTML. An isolated local Chrome session can render JavaScript when needed."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.browser_lock = Lock()
        mac_chrome = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        self.chrome = os.getenv("UKAB_CHROME") or (
            str(mac_chrome) if mac_chrome.is_file() else shutil.which("chromium")
        )

    def _render(self, endpoint: str) -> str:
        if not self.chrome:
            raise FeedError("UFCStats requested a browser. The latest verified data is shown.")
        with self.browser_lock:
            try:
                result = subprocess.run(
                    [
                        self.chrome,
                        "--headless",
                        "--disable-gpu",
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--disable-extensions",
                        "--disable-sync",
                        f"--user-data-dir={self.directory / 'chrome'}",
                        "--virtual-time-budget=7000",
                        "--timeout=7000",
                        "--dump-dom",
                        f"{UFCSTATS}{endpoint}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=13,
                    check=True,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise FeedError("UFCStats browser refresh timed out.") from exc
        return result.stdout

    def html(self, endpoint: str, marker: str, *, fresh: bool = False) -> tuple[str, bool]:
        key = re.sub(r"[^a-zA-Z0-9]+", "-", endpoint).strip("-")
        cache = self.directory / f"{key}.html"
        current = datetime.now(UTC).timestamp()
        cached = cache.read_text() if cache.exists() else None
        if cached and not fresh and current - cache.stat().st_mtime < 90:
            return cached, True
        try:
            r = fetch_url(f"{UFCSTATS}{endpoint}")
            html = r["text"] if r["status_code"] == 200 else ""
            if marker not in html:
                html = self._render(endpoint)
            if marker not in html:
                raise FeedError("UFCStats has not published a usable page for this request.")
        except (RuntimeError, OSError) as exc:
            if cached:
                return cached, False
            raise FeedError(
                "UFCStats could not be refreshed. Showing available verified data."
            ) from exc
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.directory, delete=False
        ) as work:
            work.write(html)
        try:
            os.replace(work.name, cache)
        finally:
            Path(work.name).unlink(missing_ok=True)
        return html, True

    def schedule(self, start: date, end: date) -> tuple[list[Row], str | None]:
        entries = {c["id"]: c for c in local_cards(start, end)}
        offline = False
        for endpoint in (UPCOMING, COMPLETED):
            try:
                html, live = self.html(endpoint, "b-statistics__table")
            except FeedError:
                offline = True
                continue
            offline |= not live
            for card in card_entries(html, endpoint):
                if start.isoformat() <= card["day"] <= end.isoformat():
                    entries.setdefault(card["id"], card)
        ordered = sorted(entries.values(), key=lambda c: c["day"], reverse=True)
        return (
            ordered,
            "UFCStats refresh is behind. Showing the latest verified data." if offline else None,
        )

    def detail(self, summary: Row, *, fresh: bool = False) -> tuple[Row, bool]:
        if summary["state"] == "completed" and summary["fights"]:
            return summary, True
        try:
            html, live = self.html(
                f"/event-details/{summary['id']}", "b-fight-details", fresh=fresh
            )
            return card_details(html, summary), live
        except FeedError:
            if summary["fights"]:
                return summary, False
            raise

    def completed(self, start: date, end: date) -> tuple[list[Row], str | None]:
        summaries, notice = self.schedule(start, end)
        results = []
        for summary in summaries:
            if summary["state"] not in {"results", "completed"}:
                continue
            try:
                card, live = self.detail(summary, fresh=summary["day"] == end.isoformat())
            except FeedError:
                notice = "Some UFCStats event details are still unavailable."
                continue
            if not live:
                notice = "Some UFCStats event details are cached."
            results.append(card)
        return results, notice

    def fight_detail(self, fight: Row) -> tuple[Row, Row]:
        html, _ = self.html(f"/fight-details/{fight['id']}", "b-fight-details__person")
        result = parse_fight_result_details(html)
        stats = parse_fight_details(html)
        if result["round_ended"] is None or result["time_ended_seconds"] is None:
            raise FeedError("UFCStats has not published the result or round time.")
        return result, stats


def _mid(row: Row) -> float:
    try:
        bid, ask = float(row["yes_bid_dollars"]), float(row["yes_ask_dollars"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FeedError("Kalshi has no usable two-sided quote for this matchup.") from exc
    if not 0 < bid <= ask < 1:
        raise FeedError("Kalshi has no usable two-sided quote for this matchup.")
    return (bid + ask) / 2


def market(fight: Row) -> Row:
    try:
        r = httpx.get(
            f"{KALSHI}/markets",
            timeout=7,
            params={
                "series_ticker": "KXUFCFIGHT",
                "status": "open",
                "limit": 1000,
            },
        )
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise FeedError("Kalshi is temporarily unavailable.") from exc
    a, b = [normalized(f["name"]) for f in fight["fighters"]]
    day = date.fromisoformat(fight["day"])
    date_tokens = {(day + timedelta(days=i)).strftime("%y%b%d").upper() for i in (-1, 0, 1)}
    groups: dict[str, dict[str, Row]] = {}
    for row in data.get("markets", []):
        name = normalized(row.get("yes_sub_title") or "")
        event_ticker = row.get("event_ticker", "")
        if row.get("status") not in {"active", "open"} or name not in {a, b}:
            continue
        if event_ticker.split("-", 1)[-1][:7] not in date_tokens:
            continue
        pairs = groups.setdefault(event_ticker, {})
        if name in pairs:
            raise FeedError("Kalshi returned duplicate winner contracts.")
        pairs[name] = row
    matches = [pair for pair in groups.values() if set(pair) == {a, b}]
    if len(matches) != 1:
        raise FeedError("No unique active Kalshi winner market matches this fight.")
    rows = matches[0]
    first, second = _mid(rows[a]), _mid(rows[b])
    return {
        "probability_a": first / (first + second),
        "observed_at": datetime.now(UTC).isoformat(),
        "ticker": rows[a]["event_ticker"],
    }
