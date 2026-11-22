from __future__ import annotations

from datetime import date
from typing import Any, cast

from sqlalchemy import delete, insert, select, update
from sqlalchemy.engine import Connection
from sqlalchemy.engine.cursor import CursorResult

from ukab.app.core.sa_db import get_engine
from ukab.app.models.bout import Bout
from ukab.app.models.event import Event
from ukab.app.models.fight_stats_round import FightStatsRound
from ukab.app.models.fight_stats_totals import FightStatsTotals
from ukab.app.models.fighter import Fighter
from ukab.app.models.sig_strikes_by_position_round import SigStrikesByPositionRound
from ukab.app.models.sig_strikes_by_target_round import SigStrikesByTargetRound
from ukab.app.services.raw_read import get_latest_raw_page
from ukab.app.services.ufcstats_parse_fight import parse_fight_details

_PLACEHOLDER_EVENT_UFCSTATS_ID = "__placeholder_event__"


def _fight_ufcstats_id_from_url(fight_url: str) -> str:
    marker = "/fight-details/"
    if marker not in fight_url:
        raise ValueError(f"Unexpected fight URL (missing '{marker}'): {fight_url}")
    fight_id = fight_url.split(marker, 1)[1].split("?", 1)[0].strip("/")
    if not fight_id:
        raise ValueError(f"Could not derive fight ufcstats_id from URL: {fight_url}")
    return fight_id


def _as_int(value: object) -> int | None:
    if isinstance(value, int):
        return value
    return None


def _inserted_id(result: CursorResult[Any]) -> int:
    primary_key = result.inserted_primary_key
    if not primary_key:
        raise RuntimeError("Insert did not return a primary key.")
    inserted_id = primary_key[0]
    if inserted_id is None:
        raise RuntimeError("Insert returned a null primary key.")
    return int(inserted_id)


def _get_or_create_fighter(connection: Connection, full_name: str) -> int:
    existing = connection.execute(
        select(Fighter.id).where(Fighter.full_name == full_name).order_by(Fighter.id.asc()).limit(1)
    ).scalar_one_or_none()
    if existing is not None:
        return int(existing)

    inserted = connection.execute(
        insert(Fighter).values(
            full_name=full_name,
            ufcstats_id=None,
            height_cm=None,
            reach_cm=None,
            stance=None,
            dob=None,
        )
    )
    return _inserted_id(inserted)


def _get_or_create_placeholder_event_id(connection: Connection) -> int:
    existing = connection.execute(
        select(Event.id)
        .where(Event.ufcstats_id == _PLACEHOLDER_EVENT_UFCSTATS_ID)
        .order_by(Event.id.asc())
        .limit(1)
    ).scalar_one_or_none()
    if existing is not None:
        return int(existing)

    inserted = connection.execute(
        insert(Event).values(
            ufcstats_id=_PLACEHOLDER_EVENT_UFCSTATS_ID,
            name="Placeholder Event",
            event_date=date(1970, 1, 1),
            location=None,
        )
    )
    return _inserted_id(inserted)


def _get_or_create_bout(
    connection: Connection,
    fight_ufcstats_id: str,
    fighter_a_id: int,
    fighter_b_id: int,
    scheduled_rounds: int | None,
) -> int:
    bout_row = connection.execute(
        select(Bout.id, Bout.event_id, Bout.fighter_a_id, Bout.fighter_b_id)
        .where(Bout.ufcstats_id == fight_ufcstats_id)
        .limit(1)
    ).mappings().first()

    if bout_row is None:
        # NOTE: schema currently requires event_id NOT NULL.
        # Use a deterministic placeholder event for now.
        placeholder_event_id = _get_or_create_placeholder_event_id(connection)
        inserted = connection.execute(
            insert(Bout).values(
                ufcstats_id=fight_ufcstats_id,
                event_id=placeholder_event_id,
                fighter_a_id=fighter_a_id,
                fighter_b_id=fighter_b_id,
                weight_class=None,
                scheduled_rounds=scheduled_rounds,
                is_title_fight=False,
                winner_fighter_id=None,
                method=None,
                round_ended=None,
                time_ended_seconds=None,
            )
        )
        return _inserted_id(inserted)

    bout_id = int(bout_row["id"])
    patch: dict[str, object] = {}
    if bout_row["fighter_a_id"] is None:
        patch["fighter_a_id"] = fighter_a_id
    if bout_row["fighter_b_id"] is None:
        patch["fighter_b_id"] = fighter_b_id
    if patch:
        connection.execute(update(Bout).where(Bout.id == bout_id).values(**patch))

    return bout_id


def _fighter_id_for_row(
    row: dict[str, object],
    fighter_name_to_id: dict[str, int],
    fallback_fighter_ids: list[int],
    fallback_index: int,
) -> int:
    fighter_name_obj = row.get("fighter_name")
    fighter_name = fighter_name_obj if isinstance(fighter_name_obj, str) else ""
    if fighter_name and fighter_name in fighter_name_to_id:
        return fighter_name_to_id[fighter_name]
    # Never silently assign unknown names by position or round parity. Those
    # guesses can attach both fighters' statistics to the same identity.
    raise RuntimeError(f"Could not map fighter for parsed row: {row}")


def _replace_totals(
    connection: Connection,
    bout_id: int,
    rows: list[dict[str, object]],
    fighter_name_to_id: dict[str, int],
    fallback_fighter_ids: list[int],
) -> int:
    connection.execute(delete(FightStatsTotals).where(FightStatsTotals.bout_id == bout_id))

    count = 0
    for idx, row in enumerate(rows):
        fighter_id = _fighter_id_for_row(row, fighter_name_to_id, fallback_fighter_ids, idx)
        connection.execute(
            insert(FightStatsTotals).values(
                bout_id=bout_id,
                fighter_id=fighter_id,
                kd=_as_int(row.get("kd")),
                sig_str_landed=_as_int(row.get("sig_str_landed")),
                sig_str_attempted=_as_int(row.get("sig_str_attempted")),
                total_str_landed=_as_int(row.get("total_str_landed")),
                total_str_attempted=_as_int(row.get("total_str_attempted")),
                td_landed=_as_int(row.get("td_landed")),
                td_attempted=_as_int(row.get("td_attempted")),
                sub_attempts=_as_int(row.get("sub_attempts")),
                reversals=_as_int(row.get("reversals")),
                ctrl_seconds=_as_int(row.get("ctrl_seconds")),
                time_fought_seconds=None,
            )
        )
        count += 1
    return count


def _replace_rounds(
    connection: Connection,
    bout_id: int,
    rows: list[dict[str, object]],
    fighter_name_to_id: dict[str, int],
    fallback_fighter_ids: list[int],
) -> int:
    connection.execute(delete(FightStatsRound).where(FightStatsRound.bout_id == bout_id))

    count = 0
    for row in rows:
        round_num = _as_int(row.get("round_num"))
        if round_num is None:
            continue

        fighter_id = _fighter_id_for_row(
            row, fighter_name_to_id, fallback_fighter_ids, (round_num + 1) % 2
        )
        connection.execute(
            insert(FightStatsRound).values(
                bout_id=bout_id,
                fighter_id=fighter_id,
                round_num=round_num,
                kd=_as_int(row.get("kd")),
                sig_str_landed=_as_int(row.get("sig_str_landed")),
                sig_str_attempted=_as_int(row.get("sig_str_attempted")),
                total_str_landed=_as_int(row.get("total_str_landed")),
                total_str_attempted=_as_int(row.get("total_str_attempted")),
                td_landed=_as_int(row.get("td_landed")),
                td_attempted=_as_int(row.get("td_attempted")),
                sub_attempts=_as_int(row.get("sub_attempts")),
                reversals=_as_int(row.get("reversals")),
                ctrl_seconds=_as_int(row.get("ctrl_seconds")),
            )
        )
        count += 1
    return count


def _replace_target_breakdown(
    connection: Connection,
    bout_id: int,
    rows: list[dict[str, object]],
    fighter_name_to_id: dict[str, int],
    fallback_fighter_ids: list[int],
) -> int:
    connection.execute(
        delete(SigStrikesByTargetRound).where(SigStrikesByTargetRound.bout_id == bout_id)
    )

    count = 0
    for row in rows:
        round_num = _as_int(row.get("round_num"))
        if round_num is None:
            continue
        fighter_id = _fighter_id_for_row(
            row, fighter_name_to_id, fallback_fighter_ids, (round_num + 1) % 2
        )
        connection.execute(
            insert(SigStrikesByTargetRound).values(
                bout_id=bout_id,
                fighter_id=fighter_id,
                round_num=round_num,
                head_landed=_as_int(row.get("head_landed")),
                head_attempted=_as_int(row.get("head_attempted")),
                body_landed=_as_int(row.get("body_landed")),
                body_attempted=_as_int(row.get("body_attempted")),
                leg_landed=_as_int(row.get("leg_landed")),
                leg_attempted=_as_int(row.get("leg_attempted")),
            )
        )
        count += 1
    return count


def _replace_position_breakdown(
    connection: Connection,
    bout_id: int,
    rows: list[dict[str, object]],
    fighter_name_to_id: dict[str, int],
    fallback_fighter_ids: list[int],
) -> int:
    connection.execute(
        delete(SigStrikesByPositionRound).where(SigStrikesByPositionRound.bout_id == bout_id)
    )

    count = 0
    for row in rows:
        round_num = _as_int(row.get("round_num"))
        if round_num is None:
            continue
        fighter_id = _fighter_id_for_row(
            row, fighter_name_to_id, fallback_fighter_ids, (round_num + 1) % 2
        )
        connection.execute(
            insert(SigStrikesByPositionRound).values(
                bout_id=bout_id,
                fighter_id=fighter_id,
                round_num=round_num,
                distance_landed=_as_int(row.get("distance_landed")),
                distance_attempted=_as_int(row.get("distance_attempted")),
                clinch_landed=_as_int(row.get("clinch_landed")),
                clinch_attempted=_as_int(row.get("clinch_attempted")),
                ground_landed=_as_int(row.get("ground_landed")),
                ground_attempted=_as_int(row.get("ground_attempted")),
            )
        )
        count += 1
    return count


def persist_fight_details(fight_url: str) -> dict[str, Any]:
    content_text, _content_type = get_latest_raw_page(source="ufcstats", url=fight_url)
    parsed = parse_fight_details(content_text)

    fighters = cast(list[str], parsed.get("fighters", []))
    if len(fighters) != 2:
        raise RuntimeError(f"Expected 2 fighters from parsed page, got {len(fighters)}: {fighters}")

    totals = cast(list[dict[str, object]], parsed.get("totals", []))
    rounds = cast(list[dict[str, object]], parsed.get("rounds", []))
    by_target_round = cast(list[dict[str, object]], parsed.get("by_target_round", []))
    by_position_round = cast(list[dict[str, object]], parsed.get("by_position_round", []))

    fight_ufcstats_id = _fight_ufcstats_id_from_url(fight_url)
    scheduled_rounds = (
        max((_as_int(row.get("round_num")) or 0) for row in rounds) if rounds else None
    )

    engine = get_engine()
    with engine.begin() as connection:
        fighter_ids = [
            _get_or_create_fighter(connection, fighters[0]),
            _get_or_create_fighter(connection, fighters[1]),
        ]
        fighter_name_to_id = {fighters[0]: fighter_ids[0], fighters[1]: fighter_ids[1]}

        bout_id = _get_or_create_bout(
            connection=connection,
            fight_ufcstats_id=fight_ufcstats_id,
            fighter_a_id=fighter_ids[0],
            fighter_b_id=fighter_ids[1],
            scheduled_rounds=scheduled_rounds,
        )

        totals_count = _replace_totals(
            connection=connection,
            bout_id=bout_id,
            rows=totals,
            fighter_name_to_id=fighter_name_to_id,
            fallback_fighter_ids=fighter_ids,
        )
        rounds_count = _replace_rounds(
            connection=connection,
            bout_id=bout_id,
            rows=rounds,
            fighter_name_to_id=fighter_name_to_id,
            fallback_fighter_ids=fighter_ids,
        )
        by_target_count = _replace_target_breakdown(
            connection=connection,
            bout_id=bout_id,
            rows=by_target_round,
            fighter_name_to_id=fighter_name_to_id,
            fallback_fighter_ids=fighter_ids,
        )
        by_position_count = _replace_position_breakdown(
            connection=connection,
            bout_id=bout_id,
            rows=by_position_round,
            fighter_name_to_id=fighter_name_to_id,
            fallback_fighter_ids=fighter_ids,
        )

    return {
        "fight_url": fight_url,
        "fight_ufcstats_id": fight_ufcstats_id,
        "bout_id": bout_id,
        "fighters": fighters,
        "fighter_ids": fighter_ids,
        "totals": totals_count,
        "rounds": rounds_count,
        "by_target": by_target_count,
        "by_position": by_position_count,
    }
