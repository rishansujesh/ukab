from __future__ import annotations

from _pytest.capture import CaptureFixture
from _pytest.monkeypatch import MonkeyPatch

import ukab.app.cli.fetch_missing_fight_details as cli_module


def test_fetch_missing_fight_details_summary_and_failures(
    monkeypatch: MonkeyPatch, capsys: CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        cli_module,
        "fetch_missing_fight_details",
        lambda: {"bouts_seen": 3, "already_stored": 1, "fetched": 1, "failed": 1},
    )

    rc = cli_module.main()
    out = capsys.readouterr()

    assert rc == 1
    assert "FETCH_MISSING_FIGHT_DETAILS_DONE" in out.out
    assert "bouts_seen=3" in out.out
    assert "already_stored=1" in out.out
    assert "fetched=1" in out.out
    assert "failed=1" in out.out
