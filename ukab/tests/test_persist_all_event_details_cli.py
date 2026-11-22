from __future__ import annotations

from _pytest.capture import CaptureFixture
from _pytest.monkeypatch import MonkeyPatch

import ukab.app.cli.persist_all_event_details as cli_module


def test_persist_all_event_details_continues_on_failure(
    monkeypatch: MonkeyPatch, capsys: CaptureFixture[str]
) -> None:
    urls = [
        "http://ufcstats.com/event-details/a",
        "http://ufcstats.com/event-details/b",
        "http://ufcstats.com/event-details/c",
    ]
    monkeypatch.setattr(cli_module, "_list_stored_event_urls", lambda: urls)

    def fake_persist_event_details(event_url: str):  # type: ignore[no-untyped-def]
        if event_url.endswith("/b"):
            raise RuntimeError("boom")
        return {"fights": 2, "bouts_created": 1, "bouts_updated": 1}

    monkeypatch.setattr(cli_module, "persist_event_details", fake_persist_event_details)

    rc = cli_module.main()
    out = capsys.readouterr()

    assert rc == 1
    assert "PERSIST_ALL_EVENTS_DONE" in out.out
    assert "pages_seen=3" in out.out
    assert "events_persisted=2" in out.out
    assert "total_fights=4" in out.out
    assert "total_bouts_created=2" in out.out
    assert "total_bouts_updated=2" in out.out
    assert "failures=1" in out.out
    assert "PERSIST_EVENT_FAILURE url=http://ufcstats.com/event-details/b" in out.err
