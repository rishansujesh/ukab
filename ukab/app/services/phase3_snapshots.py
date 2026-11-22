from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection

from ukab.app.core.sa_db import get_engine
from ukab.app.models.bout import Bout
from ukab.app.models.event import Event
from ukab.app.models.fight_stats_round import FightStatsRound
from ukab.app.models.fight_stats_totals import FightStatsTotals
from ukab.app.models.fighter import Fighter
from ukab.app.models.fighter_snapshot import FighterSnapshot
from ukab.app.services.modeling_eligibility import list_modeling_eligible_bouts


def _bout_duration_minutes(round_ended: int | None, time_ended_seconds: int | None) -> float:
    if round_ended is None or time_ended_seconds is None:
        return 0.0
    if round_ended <= 0 or time_ended_seconds < 0:
        return 0.0
    return ((round_ended - 1) * 300 + time_ended_seconds) / 60.0


def _safe_div(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return num / den


def _pct(num: float, den: float) -> float | None:
    value = _safe_div(num, den)
    if value is None:
        return None
    return value * 100.0


def _nz(value: float | None) -> float:
    return 0.0 if value is None else value


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    return round(value, 6)


def _get_prior_bouts(
    connection: Connection, fighter_id: int, target_date: date
) -> list[dict[str, Any]]:
    rows = (
        connection.execute(
            select(
                Bout.id,
                Bout.fighter_a_id,
                Bout.fighter_b_id,
                Bout.winner_fighter_id,
                Bout.round_ended,
                Bout.time_ended_seconds,
                Bout.is_title_fight,
                Event.event_date,
            )
            .join(Event, Event.id == Bout.event_id)
            .where((Bout.fighter_a_id == fighter_id) | (Bout.fighter_b_id == fighter_id))
            .where(Event.event_date < target_date)
            .where(Bout.round_ended.is_not(None))
            .where(Bout.time_ended_seconds.is_not(None))
            .order_by(Event.event_date.asc(), Bout.id.asc())
        )
        .mappings()
        .all()
    )
    return [dict(row) for row in rows]


def _streaks(prior_bouts: list[dict[str, Any]], fighter_id: int) -> tuple[int, int]:
    outcomes: list[str] = []
    for row in prior_bouts:
        winner_id = row["winner_fighter_id"]
        if winner_id is None:
            outcomes.append("draw")
        elif int(winner_id) == fighter_id:
            outcomes.append("win")
        else:
            outcomes.append("loss")

    win_streak = 0
    for outcome in reversed(outcomes):
        if outcome == "win":
            win_streak += 1
        else:
            break

    loss_streak = 0
    for outcome in reversed(outcomes):
        if outcome == "loss":
            loss_streak += 1
        else:
            break
    return win_streak, loss_streak


def _build_snapshot(
    connection: Connection,
    *,
    bout_id: int,
    event_id: int,
    target_date: date,
    fighter_id: int,
) -> dict[str, Any]:
    # Intentionally only use static bio fields from fighters here.
    # Do not use fighter-level aggregate performance fields (slpm/td_avg/etc.)
    # because those are current profile aggregates and would leak future info.
    fighter = (
        connection.execute(
            select(
                Fighter.id,
                Fighter.dob,
                Fighter.height_cm,
                Fighter.reach_cm,
                Fighter.weight_lb,
                Fighter.stance,
            )
            .where(Fighter.id == fighter_id)
            .limit(1)
        )
        .mappings()
        .first()
    )
    if fighter is None:
        raise RuntimeError(f"fighter_id={fighter_id} not found")

    prior_bouts = _get_prior_bouts(connection, fighter_id=fighter_id, target_date=target_date)
    prior_bout_ids = [int(row["id"]) for row in prior_bouts]

    prior_bouts_count = len(prior_bouts)
    prior_wins = 0
    prior_losses = 0
    prior_draws_or_nc = 0
    title_bout_count = 0
    total_rounds_fought = 0
    prior_ufc_minutes = 0.0

    last_fight_date: date | None = None
    for row in prior_bouts:
        winner_id = row["winner_fighter_id"]
        if winner_id is None:
            prior_draws_or_nc += 1
        elif int(winner_id) == fighter_id:
            prior_wins += 1
        else:
            prior_losses += 1

        if bool(row["is_title_fight"]):
            title_bout_count += 1
        total_rounds_fought += int(row["round_ended"] or 0)
        prior_ufc_minutes += _bout_duration_minutes(row["round_ended"], row["time_ended_seconds"])

        row_date = row["event_date"]
        if isinstance(row_date, date):
            last_fight_date = row_date

    days_since_last_fight: int | None = None
    if last_fight_date is not None:
        days_since_last_fight = (target_date - last_fight_date).days

    age_years: float | None = None
    dob = fighter["dob"]
    if isinstance(dob, date):
        age_years = (target_date - dob).days / 365.25

    totals_rows_by_bout_fighter: dict[tuple[int, int], dict[str, Any]] = {}
    round_rows: list[dict[str, Any]] = []
    if prior_bout_ids:
        totals_rows = [
            dict(row)
            for row in connection.execute(
                select(
                    FightStatsTotals.bout_id,
                    FightStatsTotals.fighter_id,
                    FightStatsTotals.kd,
                    FightStatsTotals.sig_str_landed,
                    FightStatsTotals.sig_str_attempted,
                    FightStatsTotals.total_str_landed,
                    FightStatsTotals.total_str_attempted,
                    FightStatsTotals.td_landed,
                    FightStatsTotals.td_attempted,
                    FightStatsTotals.sub_attempts,
                ).where(FightStatsTotals.bout_id.in_(prior_bout_ids))
            ).mappings()
        ]
        for row in totals_rows:
            row_dict = dict(row)
            totals_rows_by_bout_fighter[(int(row_dict["bout_id"]), int(row_dict["fighter_id"]))] = (
                row_dict
            )

        round_rows = [
            dict(row)
            for row in connection.execute(
                select(
                    FightStatsRound.bout_id,
                    FightStatsRound.fighter_id,
                    FightStatsRound.round_num,
                    FightStatsRound.sig_str_landed,
                ).where(FightStatsRound.bout_id.in_(prior_bout_ids))
            ).mappings()
        ]

    sum_sig_landed = 0.0
    sum_sig_attempted = 0.0
    sum_kd_for = 0.0
    sum_td_landed = 0.0
    sum_td_attempted = 0.0
    sum_sub_att = 0.0

    sum_opp_sig_landed = 0.0
    sum_opp_sig_attempted = 0.0
    sum_opp_kd = 0.0
    sum_opp_td_landed = 0.0
    sum_opp_td_attempted = 0.0

    for row in prior_bouts:
        prior_bout_id = int(row["id"])
        a_id = int(row["fighter_a_id"])
        b_id = int(row["fighter_b_id"])
        opp_id = b_id if a_id == fighter_id else a_id

        mine = totals_rows_by_bout_fighter.get((prior_bout_id, fighter_id))
        opp = totals_rows_by_bout_fighter.get((prior_bout_id, opp_id))
        if mine is not None:
            sum_sig_landed += float(mine.get("sig_str_landed") or 0)
            sum_sig_attempted += float(mine.get("sig_str_attempted") or 0)
            sum_kd_for += float(mine.get("kd") or 0)
            sum_td_landed += float(mine.get("td_landed") or 0)
            sum_td_attempted += float(mine.get("td_attempted") or 0)
            sum_sub_att += float(mine.get("sub_attempts") or 0)
        if opp is not None:
            sum_opp_sig_landed += float(opp.get("sig_str_landed") or 0)
            sum_opp_sig_attempted += float(opp.get("sig_str_attempted") or 0)
            sum_opp_kd += float(opp.get("kd") or 0)
            sum_opp_td_landed += float(opp.get("td_landed") or 0)
            sum_opp_td_attempted += float(opp.get("td_attempted") or 0)

    sig_str_landed_per_min = (
        _safe_div(sum_sig_landed, prior_ufc_minutes) if prior_ufc_minutes > 0 else 0.0
    )
    sig_str_attempted_per_min = (
        _safe_div(sum_sig_attempted, prior_ufc_minutes) if prior_ufc_minutes > 0 else 0.0
    )
    sig_str_accuracy_pct = _pct(sum_sig_landed, sum_sig_attempted) if sum_sig_attempted > 0 else 0.0
    sig_str_absorbed_per_min = (
        _safe_div(sum_opp_sig_landed, prior_ufc_minutes) if prior_ufc_minutes > 0 else 0.0
    )
    sig_str_defense_proxy_pct = (
        _pct(sum_opp_sig_attempted - sum_opp_sig_landed, sum_opp_sig_attempted)
        if sum_opp_sig_attempted > 0
        else 0.0
    )
    sig_str_differential_per_min = _nz(sig_str_landed_per_min) - _nz(sig_str_absorbed_per_min)
    kd_for_per_15 = (
        _safe_div(sum_kd_for * 15.0, prior_ufc_minutes) if prior_ufc_minutes > 0 else 0.0
    )
    kd_against_per_15 = (
        _safe_div(sum_opp_kd * 15.0, prior_ufc_minutes) if prior_ufc_minutes > 0 else 0.0
    )

    td_landed_per_15 = (
        _safe_div(sum_td_landed * 15.0, prior_ufc_minutes) if prior_ufc_minutes > 0 else 0.0
    )
    td_attempted_per_15 = (
        _safe_div(sum_td_attempted * 15.0, prior_ufc_minutes) if prior_ufc_minutes > 0 else 0.0
    )
    td_accuracy_pct = _pct(sum_td_landed, sum_td_attempted) if sum_td_attempted > 0 else 0.0
    td_absorbed_per_15 = (
        _safe_div(sum_opp_td_landed * 15.0, prior_ufc_minutes) if prior_ufc_minutes > 0 else 0.0
    )
    td_defense_proxy_pct = (
        _pct(sum_opp_td_attempted - sum_opp_td_landed, sum_opp_td_attempted)
        if sum_opp_td_attempted > 0
        else 0.0
    )
    sub_att_per_15 = (
        _safe_div(sum_sub_att * 15.0, prior_ufc_minutes) if prior_ufc_minutes > 0 else 0.0
    )

    r1_landed = 0.0
    r1_rounds = 0
    r3_landed = 0.0
    r3_rounds = 0
    for row in round_rows:
        if int(row["fighter_id"]) != fighter_id:
            continue
        round_num = int(row["round_num"])
        sig_landed = float(row["sig_str_landed"] or 0)
        if round_num == 1:
            r1_landed += sig_landed
            r1_rounds += 1
        if round_num == 3:
            r3_landed += sig_landed
            r3_rounds += 1

    r1_sig_str_landed_per_min = _safe_div(r1_landed, r1_rounds * 5.0) if r1_rounds > 0 else 0.0
    r3_sig_str_landed_per_min = _safe_div(r3_landed, r3_rounds * 5.0) if r3_rounds > 0 else 0.0
    late_vs_early_sig_str_ratio = (
        _safe_div(_nz(r3_sig_str_landed_per_min), _nz(r1_sig_str_landed_per_min))
        if _nz(r1_sig_str_landed_per_min) > 0
        else 0.0
    )

    current_win_streak, current_loss_streak = _streaks(prior_bouts, fighter_id=fighter_id)

    striking_composite_v1 = (
        _nz(sig_str_differential_per_min)
        + 0.5 * _nz(sig_str_accuracy_pct)
        + 0.5 * _nz(sig_str_defense_proxy_pct)
        + _nz(kd_for_per_15)
        - _nz(kd_against_per_15)
    )
    offensive_grappling_composite_v1 = (
        _nz(td_landed_per_15) + 0.5 * _nz(td_accuracy_pct) + _nz(sub_att_per_15)
    )
    defensive_grappling_composite_v1 = _nz(td_defense_proxy_pct) - _nz(td_absorbed_per_15)

    return {
        "bout_id": bout_id,
        "fighter_id": fighter_id,
        "as_of_event_id": event_id,
        "as_of_date": target_date,
        "prior_bouts_count": prior_bouts_count,
        "prior_wins": prior_wins,
        "prior_losses": prior_losses,
        "prior_draws_or_nc": prior_draws_or_nc,
        "prior_ufc_minutes": _round(prior_ufc_minutes) or 0.0,
        "days_since_last_fight": days_since_last_fight,
        "age_years": _round(age_years),
        "height_cm": fighter["height_cm"],
        "reach_cm": fighter["reach_cm"],
        "weight_lb": fighter["weight_lb"],
        "stance": fighter["stance"],
        "sig_str_landed_per_min": _round(sig_str_landed_per_min),
        "sig_str_attempted_per_min": _round(sig_str_attempted_per_min),
        "sig_str_accuracy_pct": _round(sig_str_accuracy_pct),
        "sig_str_absorbed_per_min": _round(sig_str_absorbed_per_min),
        "sig_str_defense_proxy_pct": _round(sig_str_defense_proxy_pct),
        "sig_str_differential_per_min": _round(sig_str_differential_per_min),
        "kd_for_per_15": _round(kd_for_per_15),
        "kd_against_per_15": _round(kd_against_per_15),
        "td_landed_per_15": _round(td_landed_per_15),
        "td_attempted_per_15": _round(td_attempted_per_15),
        "td_accuracy_pct": _round(td_accuracy_pct),
        "td_absorbed_per_15": _round(td_absorbed_per_15),
        "td_defense_proxy_pct": _round(td_defense_proxy_pct),
        "sub_att_per_15": _round(sub_att_per_15),
        "r1_sig_str_landed_per_min": _round(r1_sig_str_landed_per_min),
        "r3_sig_str_landed_per_min": _round(r3_sig_str_landed_per_min),
        "late_vs_early_sig_str_ratio": _round(late_vs_early_sig_str_ratio),
        "title_bout_count": title_bout_count,
        "total_rounds_fought": total_rounds_fought,
        "current_win_streak": current_win_streak,
        "current_loss_streak": current_loss_streak,
        "striking_composite_v1": _round(striking_composite_v1),
        "offensive_grappling_composite_v1": _round(offensive_grappling_composite_v1),
        "defensive_grappling_composite_v1": _round(defensive_grappling_composite_v1),
    }


def build_fighter_snapshots() -> dict[str, int]:
    eligible = list_modeling_eligible_bouts()
    engine = get_engine()
    snapshots_created = 0
    snapshots_updated = 0
    snapshots_skipped = 0
    failed = 0

    for bout in eligible:
        bout_id = int(bout["bout_id"])
        event_id = int(bout["event_id"])
        event_date = bout["event_date"]
        fighter_ids = [int(bout["fighter_a_id"]), int(bout["fighter_b_id"])]

        for fighter_id in fighter_ids:
            try:
                with engine.begin() as connection:
                    snapshot = _build_snapshot(
                        connection,
                        bout_id=bout_id,
                        event_id=event_id,
                        target_date=event_date,
                        fighter_id=fighter_id,
                    )
                    existing = connection.execute(
                        select(FighterSnapshot.id).where(
                            FighterSnapshot.bout_id == bout_id,
                            FighterSnapshot.fighter_id == fighter_id,
                        )
                    ).scalar_one_or_none()
                    if existing is None:
                        connection.execute(insert(FighterSnapshot).values(**snapshot))
                        snapshots_created += 1
                    else:
                        connection.execute(
                            update(FighterSnapshot)
                            .where(FighterSnapshot.id == int(existing))
                            .values(**snapshot)
                        )
                        snapshots_updated += 1
            except Exception:
                failed += 1
                snapshots_skipped += 1

    return {
        "eligible_bouts_seen": len(eligible),
        "snapshots_created": snapshots_created,
        "snapshots_updated": snapshots_updated,
        "snapshots_skipped": snapshots_skipped,
        "failed": failed,
    }
