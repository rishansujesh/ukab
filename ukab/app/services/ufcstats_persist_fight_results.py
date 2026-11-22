from __future__ import annotations

import re
import sys
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import aliased

from ukab.app.core.sa_db import get_engine
from ukab.app.models.bout import Bout
from ukab.app.models.fighter import Fighter
from ukab.app.models.raw_page import RawPage
from ukab.app.services.raw_read import get_latest_raw_page
from ukab.app.services.ufcstats_parse_fight_result import parse_fight_result_details


def _fight_url_from_ufcstats_id(fight_ufcstats_id: str) -> str:
    return f"http://ufcstats.com/fight-details/{fight_ufcstats_id}"


def _name_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _winner_id_from_name(
    winner_name: str | None,
    fighter_a_id: int,
    fighter_b_id: int,
    fighter_a_name: str,
    fighter_b_name: str,
) -> int | None:
    if winner_name is None:
        return None
    wk = _name_key(winner_name)
    if wk == _name_key(fighter_a_name):
        return fighter_a_id
    if wk == _name_key(fighter_b_name):
        return fighter_b_id
    return None


def persist_all_fight_results() -> dict[str, int]:
    fighter_a = aliased(Fighter)
    fighter_b = aliased(Fighter)
    engine = get_engine()
    with engine.connect() as connection:
        bout_rows = connection.execute(
            select(
                Bout.id,
                Bout.ufcstats_id,
                Bout.fighter_a_id,
                Bout.fighter_b_id,
                fighter_a.full_name.label("fighter_a_name"),
                fighter_b.full_name.label("fighter_b_name"),
                Bout.winner_fighter_id,
                Bout.method,
                Bout.round_ended,
                Bout.time_ended_seconds,
                Bout.time_format,
                Bout.referee,
                Bout.details,
            )
            .join(fighter_a, fighter_a.id == Bout.fighter_a_id)
            .join(fighter_b, fighter_b.id == Bout.fighter_b_id)
            .where(Bout.ufcstats_id.is_not(None))
            .order_by(Bout.id.asc())
        ).mappings().all()

    bouts_seen = len(bout_rows)
    updated = 0
    no_result_or_incomplete = 0
    missing_raw_page = 0
    failed = 0

    for bout in bout_rows:
        bout_id = bout["id"]
        ufcstats_id = bout["ufcstats_id"]
        fighter_a_id = bout["fighter_a_id"]
        fighter_b_id = bout["fighter_b_id"]
        fighter_a_name = bout["fighter_a_name"]
        fighter_b_name = bout["fighter_b_name"]

        if not isinstance(ufcstats_id, str):
            no_result_or_incomplete += 1
            continue
        if not isinstance(fighter_a_id, int) or not isinstance(fighter_b_id, int):
            failed += 1
            continue
        if not isinstance(fighter_a_name, str) or not isinstance(fighter_b_name, str):
            failed += 1
            continue

        fight_url = _fight_url_from_ufcstats_id(ufcstats_id)

        try:
            with engine.connect() as connection:
                raw_exists = connection.execute(
                    select(RawPage.id)
                    .where(RawPage.source == "ufcstats")
                    .where(RawPage.url == fight_url)
                    .where(RawPage.http_status == 200)
                    .limit(1)
                ).scalar_one_or_none()
            if raw_exists is None:
                missing_raw_page += 1
                continue

            html, _content_type = get_latest_raw_page(source="ufcstats", url=fight_url)
            parsed = parse_fight_result_details(html)

            method = parsed["method"]
            round_ended = parsed["round_ended"]
            time_ended_seconds = parsed["time_ended_seconds"]
            winner_name = parsed["winner_name"]
            winner_fighter_id = _winner_id_from_name(
                winner_name,
                fighter_a_id=fighter_a_id,
                fighter_b_id=fighter_b_id,
                fighter_a_name=fighter_a_name,
                fighter_b_name=fighter_b_name,
            )

            has_result = any(
                value is not None
                for value in [
                    method,
                    round_ended,
                    time_ended_seconds,
                    winner_fighter_id,
                    parsed["time_format"],
                    parsed["referee"],
                    parsed["details"],
                ]
            )
            if not has_result:
                no_result_or_incomplete += 1
                continue

            patch: dict[str, Any] = {
                "winner_fighter_id": winner_fighter_id,
                "method": method,
                "round_ended": round_ended,
                "time_ended_seconds": time_ended_seconds,
                "time_format": parsed["time_format"],
                "referee": parsed["referee"],
                "details": parsed["details"],
            }

            current = {
                "winner_fighter_id": bout["winner_fighter_id"],
                "method": bout["method"],
                "round_ended": bout["round_ended"],
                "time_ended_seconds": bout["time_ended_seconds"],
                "time_format": bout["time_format"],
                "referee": bout["referee"],
                "details": bout["details"],
            }
            if all(current[k] == patch[k] for k in patch):
                continue

            with engine.begin() as connection:
                connection.execute(update(Bout).where(Bout.id == bout_id).values(**patch))
            updated += 1
        except Exception as exc:
            failed += 1
            print(f"PERSIST_RESULT_FAILURE url={fight_url} error={exc}", file=sys.stderr)

    return {
        "bouts_seen": bouts_seen,
        "updated": updated,
        "no_result_or_incomplete": no_result_or_incomplete,
        "missing_raw_page": missing_raw_page,
        "failed": failed,
    }
