from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection
from sqlalchemy.engine.cursor import CursorResult

from ukab.app.core.sa_db import get_engine
from ukab.app.models.bout import Bout
from ukab.app.models.event import Event
from ukab.app.models.fighter import Fighter
from ukab.app.models.raw_page import RawPage
from ukab.app.services.raw_read import get_latest_raw_page
from ukab.app.services.ufcstats_parse_event_details import ParsedEventFight, parse_event_details


def _inserted_id(result: CursorResult[Any]) -> int:
    primary_key = result.inserted_primary_key
    if not primary_key or primary_key[0] is None:
        raise RuntimeError("Insert did not return a valid primary key.")
    return int(primary_key[0])


def _event_ufcstats_id_from_url(event_url: str) -> str:
    marker = "/event-details/"
    if marker not in event_url:
        raise ValueError(f"Unexpected event URL (missing '{marker}'): {event_url}")
    event_id = event_url.split(marker, 1)[1].split("?", 1)[0].strip("/")
    if not event_id:
        raise ValueError(f"Could not derive event ufcstats_id from URL: {event_url}")
    return event_id


def _get_raw_event_page_by_id(raw_page_id: int) -> tuple[str, str]:
    engine = get_engine()
    with engine.connect() as connection:
        row = connection.execute(
            select(RawPage.source, RawPage.url, RawPage.content)
            .where(RawPage.id == raw_page_id)
            .limit(1)
        ).mappings().first()

    if row is None:
        raise RuntimeError(f"No raw page found for raw_page_id={raw_page_id}.")

    source = row["source"]
    url = row["url"]
    content = row["content"]

    if not isinstance(source, str) or source != "ufcstats":
        raise RuntimeError(f"raw_page_id={raw_page_id} is not a UFCStats page.")
    if not isinstance(url, str) or "/event-details/" not in url:
        raise RuntimeError(
            f"raw_page_id={raw_page_id} does not point to a UFCStats event-details URL."
        )
    if not isinstance(content, str):
        raise RuntimeError(f"raw_page_id={raw_page_id} content is not valid text.")

    return url, content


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


def _upsert_event(
    connection: Connection,
    event_ufcstats_id: str,
    parsed_name: str | None,
    parsed_date: date | None,
    parsed_location: str | None,
) -> int:
    existing = connection.execute(
        select(Event.id, Event.name, Event.event_date, Event.location)
        .where(Event.ufcstats_id == event_ufcstats_id)
        .limit(1)
    ).mappings().first()

    if existing is None:
        insert_values = {
            "ufcstats_id": event_ufcstats_id,
            "name": parsed_name or f"UFC Event {event_ufcstats_id}",
            "event_date": parsed_date or date(1970, 1, 1),
            "location": parsed_location,
        }
        inserted = connection.execute(insert(Event).values(**insert_values))
        return _inserted_id(inserted)

    event_id = int(existing["id"])
    patch: dict[str, object] = {}
    if parsed_name and parsed_name != existing["name"]:
        patch["name"] = parsed_name
    if parsed_date and parsed_date != existing["event_date"]:
        patch["event_date"] = parsed_date
    if parsed_location and parsed_location != existing["location"]:
        patch["location"] = parsed_location
    if patch:
        connection.execute(update(Event).where(Event.id == event_id).values(**patch))
    return event_id


def _upsert_bout(
    connection: Connection,
    event_id: int,
    fight: ParsedEventFight,
    fighter_a_id: int,
    fighter_b_id: int,
) -> tuple[int, bool]:
    existing = connection.execute(
        select(
            Bout.id,
            Bout.event_id,
            Bout.fighter_a_id,
            Bout.fighter_b_id,
            Bout.weight_class,
            Bout.is_title_fight,
        )
        .where(Bout.ufcstats_id == fight["fight_ufcstats_id"])
        .limit(1)
    ).mappings().first()

    if existing is None:
        inserted = connection.execute(
            insert(Bout).values(
                ufcstats_id=fight["fight_ufcstats_id"],
                event_id=event_id,
                fighter_a_id=fighter_a_id,
                fighter_b_id=fighter_b_id,
                weight_class=fight["weight_class"],
                scheduled_rounds=None,
                is_title_fight=fight["is_title_fight"],
                winner_fighter_id=None,
                method=None,
                round_ended=None,
                time_ended_seconds=None,
            )
        )
        return _inserted_id(inserted), True

    bout_id = int(existing["id"])
    patch: dict[str, object] = {}
    if existing["event_id"] != event_id:
        patch["event_id"] = event_id
    if existing["fighter_a_id"] != fighter_a_id:
        patch["fighter_a_id"] = fighter_a_id
    if existing["fighter_b_id"] != fighter_b_id:
        patch["fighter_b_id"] = fighter_b_id
    if existing["weight_class"] != fight["weight_class"]:
        patch["weight_class"] = fight["weight_class"]
    if bool(existing["is_title_fight"]) != fight["is_title_fight"]:
        patch["is_title_fight"] = fight["is_title_fight"]
    if patch:
        connection.execute(update(Bout).where(Bout.id == bout_id).values(**patch))
    return bout_id, False


def persist_event_details(
    event_url: str | None = None,
    raw_page_id: int | None = None,
) -> dict[str, Any]:
    if (event_url is None and raw_page_id is None) or (
        event_url is not None and raw_page_id is not None
    ):
        raise ValueError("Provide exactly one of event_url or raw_page_id.")

    resolved_event_url: str
    html: str
    if event_url is not None:
        resolved_event_url = event_url
        html, _content_type = get_latest_raw_page(source="ufcstats", url=event_url)
    else:
        if raw_page_id is None:
            raise ValueError("raw_page_id is required when event_url is not provided.")
        resolved_event_url, html = _get_raw_event_page_by_id(raw_page_id=raw_page_id)

    parsed = parse_event_details(html)
    event_ufcstats_id = _event_ufcstats_id_from_url(resolved_event_url)

    fights = parsed["fights"]
    engine = get_engine()
    with engine.begin() as connection:
        event_id = _upsert_event(
            connection=connection,
            event_ufcstats_id=event_ufcstats_id,
            parsed_name=parsed["event_name"],
            parsed_date=parsed["event_date"],
            parsed_location=parsed["location"],
        )

        bout_created = 0
        bout_updated = 0
        for fight in fights:
            fighter_a_id = _get_or_create_fighter(connection, fight["fighter_a_name"])
            fighter_b_id = _get_or_create_fighter(connection, fight["fighter_b_name"])
            _bout_id, created = _upsert_bout(
                connection=connection,
                event_id=event_id,
                fight=fight,
                fighter_a_id=fighter_a_id,
                fighter_b_id=fighter_b_id,
            )
            if created:
                bout_created += 1
            else:
                bout_updated += 1

    return {
        "event_id": event_id,
        "event_url": resolved_event_url,
        "event_ufcstats_id": event_ufcstats_id,
        "event_name": parsed["event_name"],
        "fights": len(fights),
        "bouts_created": bout_created,
        "bouts_updated": bout_updated,
    }
