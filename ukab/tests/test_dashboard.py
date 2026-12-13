from __future__ import annotations

from pathlib import Path

from ukab.app.dashboard.ledger import Ledger, score_forecast
from ukab.app.dashboard.sources import card_details


def test_ufcstats_modern_card_rows_keep_stable_ids_and_winner() -> None:
    html = """
    <h2 class="b-content__title">UFC Fight Night</h2>
    <ul><li class="b-list__box-list-item">Date: July 11, 2026</li></ul>
    <table><thead><tr><th>W/L</th><th>Fighter</th><th>KD</th><th>STR</th>
    <th>TD</th><th>SUB</th><th>Weight class</th><th>Method</th><th>Round</th><th>Time</th>
    </tr></thead><tbody>
    <tr data-href="/fight-details/0000000000000001">
    <td><i class="b-flag__text">Win</i></td>
    <td><a href="/fighter-details/0000000000000002">Zack</a>
    <a href="/fighter-details/0000000000000003">Alex</a></td>
    <td></td><td></td><td></td><td></td><td>Lightweight<img alt="Title fight"></td>
    <td>U-DEC</td><td>3</td><td>5:00</td></tr>
    </tbody></table>
    """
    card = card_details(html, {"id": "0000000000000000", "day": "2026-07-11", "name": "UFC"})
    fight = card["fights"][0]
    assert card["state"] == "completed"
    assert fight["title"]
    assert [f["name"] for f in fight["fighters"]] == ["Alex", "Zack"]
    assert fight["winner"] == "0000000000000002"


def test_feedback_preserves_first_forecast_and_excludes_same_day(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.sqlite3")
    first = {
        "fight_id": "first",
        "day": "2026-12-12",
        "issued_at": "2026-12-11T18:00:00+00:00",
        "ukab_a": 0.8,
        "market_a": 0.6,
        "blend_a": 0.65,
        "verified_pre_fight": True,
        "fighters": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}],
    }
    ledger.save(first)
    ledger.save(dict(first, ukab_a=0.4, market_a=0.4, blend_a=0.4))
    ledger.save(dict(first, fight_id="same-day", verified_pre_fight=False))
    ledger.settle(
        [
            {
                "fights": [
                    {"id": k, "winner": "b", "state": "post", "detail": "Decision"}
                    for k in ("first", "same-day")
                ]
            }
        ]
    )
    score = score_forecast(first, "b", "ukab")
    assert score["confidence"] == 0.8
    assert score["correct"] is False
    report = ledger.feedback()
    assert report["ukab"]["bouts"] == 1
    assert report["ukab"]["correct"] == 0
    assert abs(report["ukab"]["brier"] - 0.64) < 1e-12
    assert report["blend"]["bouts"] == 1
