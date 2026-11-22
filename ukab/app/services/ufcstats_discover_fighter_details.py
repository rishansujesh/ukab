from __future__ import annotations

import re
from typing import TypedDict

from bs4 import BeautifulSoup
from sqlalchemy import select, update

from ukab.app.core.sa_db import get_engine
from ukab.app.models.fighter import Fighter
from ukab.app.models.raw_page import RawPage


class FighterDiscoverySummary(TypedDict):
    fighters_seen: int
    fighter_urls_discovered: int


def _clean_text(value: str) -> str:
    return " ".join(value.split())


def _fighter_id_from_url(url: str) -> str | None:
    marker = "/fighter-details/"
    if marker not in url:
        return None
    fighter_id = url.split(marker, 1)[1].split("?", 1)[0].strip("/")
    if not fighter_id:
        return None
    if not re.fullmatch(r"[0-9a-fA-F]+", fighter_id):
        return None
    return fighter_id


def discover_and_update_fighter_ufcstats_ids() -> FighterDiscoverySummary:
    engine = get_engine()
    with engine.begin() as connection:
        fighters = connection.execute(
            select(Fighter.id, Fighter.full_name, Fighter.ufcstats_id)
        ).mappings().all()
        name_to_fighter_ids: dict[str, list[int]] = {}
        for row in fighters:
            name = row["full_name"]
            fighter_id = row["id"]
            if not isinstance(name, str) or not isinstance(fighter_id, int):
                continue
            clean_name = _clean_text(name)
            if clean_name not in name_to_fighter_ids:
                name_to_fighter_ids[clean_name] = []
            name_to_fighter_ids[clean_name].append(fighter_id)

        raw_rows = connection.execute(
            select(RawPage.content)
            .where(RawPage.source == "ufcstats")
            .where(RawPage.url.like("http://ufcstats.com/fight-details/%"))
            .where(RawPage.http_status == 200)
        ).scalars()

        discovered_by_fighter_id: dict[int, str] = {}
        for content in raw_rows:
            if not isinstance(content, str):
                continue
            soup = BeautifulSoup(content, "html.parser")
            for link in soup.find_all("a", href=True):
                href = link.get("href")
                if not isinstance(href, str) or "/fighter-details/" not in href:
                    continue
                fighter_ufcstats_id = _fighter_id_from_url(href)
                if fighter_ufcstats_id is None:
                    continue
                name = _clean_text(link.get_text(" ", strip=True))
                if not name:
                    continue
                fighter_ids = name_to_fighter_ids.get(name, [])
                if len(fighter_ids) != 1:
                    continue
                discovered_by_fighter_id[fighter_ids[0]] = fighter_ufcstats_id

        discovered_count = 0
        for fighter_id, fighter_ufcstats_id in discovered_by_fighter_id.items():
            existing = connection.execute(
                select(Fighter.ufcstats_id).where(Fighter.id == fighter_id).limit(1)
            ).scalar_one_or_none()
            if existing == fighter_ufcstats_id:
                continue
            if isinstance(existing, str) and existing:
                continue
            connection.execute(
                update(Fighter).where(Fighter.id == fighter_id).values(
                    ufcstats_id=fighter_ufcstats_id
                )
            )
            discovered_count += 1

        fighters_seen = connection.execute(select(Fighter.id)).scalars().all()

    return {
        "fighters_seen": len(fighters_seen),
        "fighter_urls_discovered": discovered_count,
    }
