from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.sql.elements import ColumnElement

from ukab.app.core.sa_db import get_engine
from ukab.app.models.bout import Bout
from ukab.app.models.event import Event


def _is_womens_weight_class_expr() -> ColumnElement[bool]:
    return func.lower(func.coalesce(Bout.weight_class, "")).like("women%")


def _is_completed_expr() -> ColumnElement[bool]:
    return Bout.round_ended.is_not(None) & Bout.time_ended_seconds.is_not(None)


def summarize_modeling_eligible_bouts() -> dict[str, int]:
    engine = get_engine()
    with engine.connect() as connection:
        total_bouts = int(connection.execute(select(func.count()).select_from(Bout)).scalar_one())

        completed_results = int(
            connection.execute(select(func.count()).select_from(Bout).where(_is_completed_expr()))
            .scalar_one()
        )
        completed_with_winner = int(
            connection.execute(
                select(func.count())
                .select_from(Bout)
                .where(_is_completed_expr())
                .where(Bout.winner_fighter_id.is_not(None))
            ).scalar_one()
        )
        excluded_womens = int(
            connection.execute(select(func.count()).select_from(Bout).where(_is_womens_weight_class_expr()))
            .scalar_one()
        )
        excluded_draw_or_no_winner = int(
            connection.execute(
                select(func.count())
                .select_from(Bout)
                .where(_is_completed_expr())
                .where(Bout.winner_fighter_id.is_(None))
            ).scalar_one()
        )
        excluded_incomplete = int(
            connection.execute(select(func.count()).select_from(Bout).where(~_is_completed_expr())).scalar_one()
        )
        eligible_bouts = int(
            connection.execute(
                select(func.count())
                .select_from(Bout)
                .where(_is_completed_expr())
                .where(Bout.winner_fighter_id.is_not(None))
                .where(~_is_womens_weight_class_expr())
                .where(Bout.fighter_a_id.is_not(None))
                .where(Bout.fighter_b_id.is_not(None))
            ).scalar_one()
        )

    return {
        "total_bouts": total_bouts,
        "completed_results": completed_results,
        "completed_with_winner": completed_with_winner,
        "excluded_womens": excluded_womens,
        "excluded_draw_or_no_winner": excluded_draw_or_no_winner,
        "excluded_incomplete": excluded_incomplete,
        "eligible_bouts": eligible_bouts,
    }


def list_modeling_eligible_bouts() -> list[dict[str, Any]]:
    engine = get_engine()
    with engine.connect() as connection:
        rows = connection.execute(
            select(
                Bout.id,
                Bout.event_id,
                Event.event_date,
                Bout.fighter_a_id,
                Bout.fighter_b_id,
                Bout.winner_fighter_id,
                Bout.weight_class,
            )
            .join(Event, Event.id == Bout.event_id)
            .where(_is_completed_expr())
            .where(Bout.winner_fighter_id.is_not(None))
            .where(~_is_womens_weight_class_expr())
            .where(Bout.fighter_a_id.is_not(None))
            .where(Bout.fighter_b_id.is_not(None))
            .order_by(Event.event_date.asc(), Bout.id.asc())
        ).mappings().all()

    eligible: list[dict[str, Any]] = []
    for row in rows:
        event_date = row["event_date"]
        if not isinstance(event_date, date):
            continue
        eligible.append(
            {
                "bout_id": int(row["id"]),
                "event_id": int(row["event_id"]),
                "event_date": event_date,
                "fighter_a_id": int(row["fighter_a_id"]),
                "fighter_b_id": int(row["fighter_b_id"]),
                "winner_fighter_id": int(row["winner_fighter_id"]),
                "weight_class": row["weight_class"],
            }
        )
    return eligible
