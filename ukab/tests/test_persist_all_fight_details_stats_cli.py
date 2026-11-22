from __future__ import annotations

from _pytest.capture import CaptureFixture
from _pytest.monkeypatch import MonkeyPatch

import ukab.app.cli.persist_all_fight_details_stats as cli_module


def test_persist_all_fight_stats_summary_and_failure_handling(
    monkeypatch: MonkeyPatch, capsys: CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        cli_module,
        "persist_all_fight_details_stats",
        lambda: {
            "bouts_seen": 4,
            "persisted": 1,
            "missing_raw_page": 1,
            "no_stats_or_incomplete": 1,
            "failed": 1,
            "total_totals_rows": 2,
            "total_round_rows": 10,
            "total_target_rows": 10,
            "total_position_rows": 10,
        },
    )

    rc = cli_module.main()
    out = capsys.readouterr()

    assert rc == 1
    assert "PERSIST_ALL_FIGHT_STATS_DONE" in out.out
    assert "bouts_seen=4" in out.out
    assert "persisted=1" in out.out
    assert "missing_raw_page=1" in out.out
    assert "no_stats_or_incomplete=1" in out.out
    assert "failed=1" in out.out
    assert "total_totals_rows=2" in out.out
    assert "total_round_rows=10" in out.out
    assert "total_target_rows=10" in out.out
    assert "total_position_rows=10" in out.out
