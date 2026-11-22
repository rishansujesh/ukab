from __future__ import annotations

import sys
from typing import Any

from sqlalchemy import select, update

from ukab.app.core.sa_db import get_engine
from ukab.app.models.fighter import Fighter
from ukab.app.models.raw_page import RawPage
from ukab.app.services.raw_read import get_latest_raw_page
from ukab.app.services.ufcstats_parse_fighter_details import parse_fighter_details


def _fighter_url_from_id(fighter_ufcstats_id: str) -> str:
    return f"http://ufcstats.com/fighter-details/{fighter_ufcstats_id}"


def _rows_equal(a: object, b: object) -> bool:
    return a == b


def persist_all_fighter_details() -> dict[str, int]:
    engine = get_engine()
    with engine.connect() as connection:
        fighter_rows = connection.execute(
            select(Fighter.id, Fighter.ufcstats_id).order_by(Fighter.id.asc())
        ).mappings().all()

    fighters_seen = len(fighter_rows)
    parsed = 0
    updated = 0
    missing_raw_page = 0
    failed = 0

    for row in fighter_rows:
        fighter_id = row["id"]
        fighter_ufcstats_id = row["ufcstats_id"]
        if not isinstance(fighter_id, int) or not isinstance(fighter_ufcstats_id, str):
            missing_raw_page += 1
            continue

        fighter_url = _fighter_url_from_id(fighter_ufcstats_id)

        try:
            with engine.connect() as connection:
                raw_exists = connection.execute(
                    select(RawPage.id)
                    .where(RawPage.source == "ufcstats")
                    .where(RawPage.url == fighter_url)
                    .where(RawPage.http_status == 200)
                    .limit(1)
                ).scalar_one_or_none()
            if raw_exists is None:
                missing_raw_page += 1
                continue

            html, _content_type = get_latest_raw_page(source="ufcstats", url=fighter_url)
            parsed_payload = parse_fighter_details(html, source_url=fighter_url)
            parsed += 1

            with engine.begin() as connection:
                existing = connection.execute(
                    select(
                        Fighter.ufcstats_id,
                        Fighter.height_cm,
                        Fighter.weight_lb,
                        Fighter.reach_cm,
                        Fighter.stance,
                        Fighter.dob,
                        Fighter.slpm,
                        Fighter.str_acc_pct,
                        Fighter.sapm,
                        Fighter.str_def_pct,
                        Fighter.td_avg,
                        Fighter.td_acc_pct,
                        Fighter.td_def_pct,
                        Fighter.sub_avg,
                    )
                    .where(Fighter.id == fighter_id)
                    .limit(1)
                ).mappings().first()
                if existing is None:
                    failed += 1
                    print(
                        f"PERSIST_FIGHTER_FAILURE url={fighter_url} error=fighter_not_found",
                        file=sys.stderr,
                    )
                    continue

                patch: dict[str, Any] = {}
                for key in [
                    "ufcstats_id",
                    "height_cm",
                    "weight_lb",
                    "reach_cm",
                    "stance",
                    "dob",
                    "slpm",
                    "str_acc_pct",
                    "sapm",
                    "str_def_pct",
                    "td_avg",
                    "td_acc_pct",
                    "td_def_pct",
                    "sub_avg",
                ]:
                    new_value = parsed_payload.get(key)
                    existing_value = existing[key]
                    if not _rows_equal(existing_value, new_value):
                        patch[key] = new_value

                if patch:
                    connection.execute(
                        update(Fighter).where(Fighter.id == fighter_id).values(**patch)
                    )
                    updated += 1
        except Exception as exc:
            failed += 1
            print(f"PERSIST_FIGHTER_FAILURE url={fighter_url} error={exc}", file=sys.stderr)

    return {
        "fighters_seen": fighters_seen,
        "parsed": parsed,
        "updated": updated,
        "missing_raw_page": missing_raw_page,
        "failed": failed,
    }
