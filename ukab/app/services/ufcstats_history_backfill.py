from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from sqlalchemy import func, select

from ukab.app.core.sa_db import get_engine
from ukab.app.models.raw_page import RawPage
from ukab.app.services.modeling_eligibility import summarize_modeling_eligible_bouts
from ukab.app.services.phase3_snapshots import build_fighter_snapshots
from ukab.app.services.phase3_training_features import build_training_features
from ukab.app.services.raw_read import get_latest_raw_page
from ukab.app.services.ufcstats_bulk_ops import (
    fetch_missing_fight_details,
    fetch_missing_fighter_details,
    persist_all_fight_details_stats,
)
from ukab.app.services.ufcstats_parse_events import (
    COMPLETED_EVENTS_URL,
    CompletedEventEntry,
    extract_completed_event_entries,
)
from ukab.app.services.ufcstats_persist_event import persist_event_details
from ukab.app.services.ufcstats_persist_fight_results import persist_all_fight_results
from ukab.app.services.ufcstats_persist_fighter_details import persist_all_fighter_details
from ukab.app.services.ufcstats_raw_fetch import fetch_and_store_with_result


@dataclass
class BackfillOptions:
    since_date: date
    limit: int | None
    dry_run: bool
    skip_fetch_events: bool
    skip_fetch_fights: bool
    skip_fighter_details: bool
    skip_rebuild_phase3: bool


def _ensure_completed_events_index(dry_run: bool) -> str:
    try:
        html, _ = get_latest_raw_page(source="ufcstats", url=COMPLETED_EVENTS_URL)
        return html
    except Exception:
        if dry_run:
            raise
        fetch_and_store_with_result(COMPLETED_EVENTS_URL)
        html, _ = get_latest_raw_page(source="ufcstats", url=COMPLETED_EVENTS_URL)
        return html


def _filter_entries(
    entries: list[CompletedEventEntry], since_date: date, limit: int | None
) -> list[CompletedEventEntry]:
    filtered = [e for e in entries if e["event_date"] is None or e["event_date"] >= since_date]
    if limit is not None and limit >= 0:
        return filtered[:limit]
    return filtered


def _successful_raw_event_urls() -> set[str]:
    engine = get_engine()
    with engine.connect() as connection:
        rows = connection.execute(
            select(RawPage.url)
            .where(RawPage.source == "ufcstats")
            .where(RawPage.url.like("http://ufcstats.com/event-details/%"))
            .where(RawPage.http_status == 200)
        ).scalars()
        return {url for url in rows if isinstance(url, str)}


def _count_training_rows() -> tuple[int, int]:
    from ukab.app.models.bout_training_feature import BoutTrainingFeature
    from ukab.app.models.fighter_snapshot import FighterSnapshot

    engine = get_engine()
    with engine.connect() as connection:
        snapshots = int(
            connection.execute(select(func.count()).select_from(FighterSnapshot)).scalar_one()
        )
        features = int(
            connection.execute(select(func.count()).select_from(BoutTrainingFeature)).scalar_one()
        )
    return snapshots, features


def backfill_ufcstats_history(options: BackfillOptions) -> dict[str, Any]:
    html = _ensure_completed_events_index(dry_run=options.dry_run)
    entries = extract_completed_event_entries(html)
    selected = _filter_entries(entries, since_date=options.since_date, limit=options.limit)
    selected_urls = [entry["event_url"] for entry in selected]

    successful_event_urls = _successful_raw_event_urls()
    event_pages_already_stored = sum(1 for u in selected_urls if u in successful_event_urls)
    event_urls_to_fetch = [u for u in selected_urls if u not in successful_event_urls]

    if options.dry_run:
        return {
            "mode": "dry_run",
            "completed_event_urls_seen": len(entries),
            "event_urls_selected": len(selected_urls),
            "event_pages_already_stored": event_pages_already_stored,
            "event_pages_to_fetch": len(event_urls_to_fetch),
            "estimated_fight_pages_to_fetch": "unknown",
            "would_rebuild_phase3": not options.skip_rebuild_phase3,
        }

    event_pages_fetched = 0
    failures = 0
    if not options.skip_fetch_events:
        for url in event_urls_to_fetch:
            try:
                fetch_and_store_with_result(url)
                event_pages_fetched += 1
            except Exception:
                failures += 1

    events_persisted = 0
    bouts_created = 0
    bouts_updated = 0
    for event_url in selected_urls:
        try:
            persisted = persist_event_details(event_url=event_url)
            events_persisted += 1
            bouts_created += int(persisted.get("bouts_created", 0))
            bouts_updated += int(persisted.get("bouts_updated", 0))
        except Exception:
            failures += 1

    fight_fetch_summary = {"bouts_seen": 0, "already_stored": 0, "fetched": 0, "failed": 0}
    if not options.skip_fetch_fights:
        fight_fetch_summary = fetch_missing_fight_details()
        failures += int(fight_fetch_summary["failed"])

    fight_stats_summary = persist_all_fight_details_stats()
    failures += int(fight_stats_summary["failed"])

    results_summary = persist_all_fight_results()
    failures += int(results_summary["failed"])

    fighter_fetch_summary = {
        "fighters_seen": 0,
        "already_stored": 0,
        "fetched": 0,
        "missing_url": 0,
        "failed": 0,
    }
    fighter_details_summary = {
        "fighters_seen": 0,
        "parsed": 0,
        "updated": 0,
        "missing_raw_page": 0,
        "failed": 0,
    }
    if not options.skip_fighter_details:
        fighter_fetch_summary = fetch_missing_fighter_details()
        failures += int(fighter_fetch_summary["failed"])
        fighter_details_summary = persist_all_fighter_details()
        failures += int(fighter_details_summary["failed"])

    snapshot_summary = {
        "eligible_bouts_seen": 0,
        "snapshots_created": 0,
        "snapshots_updated": 0,
        "snapshots_skipped": 0,
        "failed": 0,
    }
    feature_summary = {
        "eligible_bouts_seen": 0,
        "feature_rows_created": 0,
        "feature_rows_updated": 0,
        "skipped": 0,
        "failed": 0,
    }
    if not options.skip_rebuild_phase3:
        snapshot_summary = build_fighter_snapshots()
        feature_summary = build_training_features()
        failures += int(snapshot_summary["failed"]) + int(feature_summary["failed"])

    eligible_summary = summarize_modeling_eligible_bouts()
    snapshot_count, feature_count = _count_training_rows()

    return {
        "mode": "done",
        "completed_event_urls_seen": len(entries),
        "event_urls_selected": len(selected_urls),
        "event_pages_fetched": event_pages_fetched,
        "event_pages_already_stored": event_pages_already_stored,
        "events_persisted": events_persisted,
        "bouts_created": bouts_created,
        "bouts_updated": bouts_updated,
        "fight_pages_fetched": int(fight_fetch_summary["fetched"]),
        "fight_pages_already_stored": int(fight_fetch_summary["already_stored"]),
        "fight_stats_persisted": int(fight_stats_summary["persisted"]),
        "fight_results_persisted_or_seen": int(results_summary["updated"]),
        "fighter_pages_fetched": int(fighter_fetch_summary["fetched"]),
        "fighter_pages_already_stored": int(fighter_fetch_summary["already_stored"]),
        "fighter_details_parsed": int(fighter_details_summary["parsed"]),
        "eligible_bouts": int(eligible_summary["eligible_bouts"]),
        "fighter_snapshots": snapshot_count,
        "training_feature_rows": feature_count,
        "failures": failures,
    }
