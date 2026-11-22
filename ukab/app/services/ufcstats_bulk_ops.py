from __future__ import annotations

import sys

from sqlalchemy import distinct, select

from ukab.app.core.sa_db import get_engine
from ukab.app.models.bout import Bout
from ukab.app.models.fighter import Fighter
from ukab.app.models.raw_page import RawPage
from ukab.app.services.raw_read import get_latest_raw_page
from ukab.app.services.ufcstats_discover_fighter_details import (
    discover_and_update_fighter_ufcstats_ids,
)
from ukab.app.services.ufcstats_parse_fight import parse_fight_details
from ukab.app.services.ufcstats_persist_fight import persist_fight_details
from ukab.app.services.ufcstats_raw_fetch import fetch_and_store


def _fight_url_from_ufcstats_id(fight_ufcstats_id: str) -> str:
    return f"http://ufcstats.com/fight-details/{fight_ufcstats_id}"


def _fighter_url_from_ufcstats_id(fighter_ufcstats_id: str) -> str:
    return f"http://ufcstats.com/fighter-details/{fighter_ufcstats_id}"


def fetch_missing_fight_details() -> dict[str, int]:
    engine = get_engine()
    with engine.connect() as connection:
        ids = list(
            connection.execute(
                select(Bout.ufcstats_id)
                .where(Bout.ufcstats_id.is_not(None))
                .order_by(Bout.ufcstats_id.asc())
            ).scalars()
        )
        successful_urls = {
            url
            for url in connection.execute(
                select(distinct(RawPage.url))
                .where(RawPage.source == "ufcstats")
                .where(RawPage.url.like("http://ufcstats.com/fight-details/%"))
                .where(RawPage.http_status == 200)
            ).scalars()
            if isinstance(url, str)
        }

    fight_urls = [_fight_url_from_ufcstats_id(v) for v in ids if isinstance(v, str)]
    bouts_seen = len(fight_urls)
    already_stored = 0
    fetched = 0
    failed = 0

    for fight_url in fight_urls:
        if fight_url in successful_urls:
            already_stored += 1
            continue
        try:
            fetch_and_store(fight_url)
            fetched += 1
        except Exception as exc:
            failed += 1
            print(f"FETCH_FIGHT_FAILURE url={fight_url} error={exc}", file=sys.stderr)

    return {
        "bouts_seen": bouts_seen,
        "already_stored": already_stored,
        "fetched": fetched,
        "failed": failed,
    }


def persist_all_fight_details_stats() -> dict[str, int]:
    engine = get_engine()
    with engine.connect() as connection:
        ids = list(
            connection.execute(
                select(Bout.ufcstats_id)
                .where(Bout.ufcstats_id.is_not(None))
                .order_by(Bout.ufcstats_id.asc())
            ).scalars()
        )
    fight_urls = [_fight_url_from_ufcstats_id(v) for v in ids if isinstance(v, str)]

    bouts_seen = len(fight_urls)
    persisted = 0
    missing_raw_page = 0
    no_stats_or_incomplete = 0
    failed = 0
    total_totals_rows = 0
    total_round_rows = 0
    total_target_rows = 0
    total_position_rows = 0

    for fight_url in fight_urls:
        try:
            with engine.connect() as connection:
                raw_ok = connection.execute(
                    select(RawPage.id)
                    .where(RawPage.source == "ufcstats")
                    .where(RawPage.url == fight_url)
                    .where(RawPage.http_status == 200)
                    .limit(1)
                ).scalar_one_or_none()
            if raw_ok is None:
                missing_raw_page += 1
                continue

            content_text, _content_type = get_latest_raw_page(source="ufcstats", url=fight_url)
            parsed = parse_fight_details(content_text)
            has_stats = bool(
                parsed.get("totals", [])
                or parsed.get("rounds", [])
                or parsed.get("by_target_round", [])
                or parsed.get("by_position_round", [])
            )
            if not has_stats:
                no_stats_or_incomplete += 1
                continue

            result = persist_fight_details(fight_url)
            persisted += 1
            total_totals_rows += int(result.get("totals", 0))
            total_round_rows += int(result.get("rounds", 0))
            total_target_rows += int(result.get("by_target", 0))
            total_position_rows += int(result.get("by_position", 0))
        except Exception as exc:
            failed += 1
            print(f"PERSIST_FIGHT_FAILURE url={fight_url} error={exc}", file=sys.stderr)

    return {
        "bouts_seen": bouts_seen,
        "persisted": persisted,
        "missing_raw_page": missing_raw_page,
        "no_stats_or_incomplete": no_stats_or_incomplete,
        "failed": failed,
        "total_totals_rows": total_totals_rows,
        "total_round_rows": total_round_rows,
        "total_target_rows": total_target_rows,
        "total_position_rows": total_position_rows,
    }


def fetch_missing_fighter_details() -> dict[str, int]:
    discovery = discover_and_update_fighter_ufcstats_ids()
    fighters_seen = int(discovery.get("fighters_seen", 0))
    fighter_urls_discovered = int(discovery.get("fighter_urls_discovered", 0))

    engine = get_engine()
    with engine.connect() as connection:
        fighter_ids = [
            v
            for v in connection.execute(
                select(Fighter.ufcstats_id)
                .where(Fighter.ufcstats_id.is_not(None))
                .order_by(Fighter.ufcstats_id.asc())
            ).scalars()
            if isinstance(v, str) and v
        ]
        successful_urls = {
            url
            for url in connection.execute(
                select(distinct(RawPage.url))
                .where(RawPage.source == "ufcstats")
                .where(RawPage.url.like("http://ufcstats.com/fighter-details/%"))
                .where(RawPage.http_status == 200)
            ).scalars()
            if isinstance(url, str)
        }

    already_stored = 0
    fetched = 0
    failed = 0
    for fighter_ufcstats_id in fighter_ids:
        fighter_url = _fighter_url_from_ufcstats_id(fighter_ufcstats_id)
        if fighter_url in successful_urls:
            already_stored += 1
            continue
        try:
            fetch_and_store(fighter_url)
            fetched += 1
        except Exception as exc:
            failed += 1
            print(f"FETCH_FIGHTER_FAILURE url={fighter_url} error={exc}", file=sys.stderr)

    missing_url = max(fighters_seen - len(fighter_ids), 0)
    return {
        "fighters_seen": fighters_seen,
        "fighter_urls_discovered": fighter_urls_discovered,
        "already_stored": already_stored,
        "fetched": fetched,
        "missing_url": missing_url,
        "failed": failed,
    }
