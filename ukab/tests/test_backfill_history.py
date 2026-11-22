from __future__ import annotations

from datetime import date

from pytest import MonkeyPatch

import ukab.app.services.ufcstats_history_backfill as backfill_module


def test_backfill_dry_run_filters_since_date(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(backfill_module, "_ensure_completed_events_index", lambda dry_run: "html")
    monkeypatch.setattr(
        backfill_module,
        "extract_completed_event_entries",
        lambda _html: [
            {"event_url": "http://ufcstats.com/event-details/old", "event_date": date(2010, 1, 1)},
            {"event_url": "http://ufcstats.com/event-details/new", "event_date": date(2018, 1, 1)},
            {"event_url": "http://ufcstats.com/event-details/nodate", "event_date": None},
        ],
    )
    monkeypatch.setattr(
        backfill_module, "_successful_raw_event_urls", lambda: {"http://ufcstats.com/event-details/new"}
    )

    summary = backfill_module.backfill_ufcstats_history(
        backfill_module.BackfillOptions(
            since_date=date(2013, 1, 1),
            limit=None,
            dry_run=True,
            skip_fetch_events=False,
            skip_fetch_fights=False,
            skip_fighter_details=False,
            skip_rebuild_phase3=False,
        )
    )

    assert summary["mode"] == "dry_run"
    assert summary["completed_event_urls_seen"] == 3
    assert summary["event_urls_selected"] == 2
    assert summary["event_pages_already_stored"] == 1
    assert summary["event_pages_to_fetch"] == 1
