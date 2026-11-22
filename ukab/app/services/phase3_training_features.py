from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection

from ukab.app.core.sa_db import get_engine
from ukab.app.models.bout_training_feature import BoutTrainingFeature
from ukab.app.models.fighter_snapshot import FighterSnapshot
from ukab.app.services.modeling_eligibility import list_modeling_eligible_bouts


def _to_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def _diff(a: object, b: object) -> float | None:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return None
    return round(float(a) - float(b), 6)


def _round(value: float) -> float:
    return round(value, 6)


def _reach_stance_interaction(a: dict[str, Any], b: dict[str, Any]) -> float | None:
    reach = _diff(a["reach_cm"], b["reach_cm"])
    if reach is None or not a["stance"] or not b["stance"]:
        return None
    return _round(reach * _is_open_stance(a["stance"], b["stance"]))


def _is_open_stance(a: object, b: object) -> float:
    if isinstance(a, str) and isinstance(b, str) and a and b and a.lower() != b.lower():
        return 1.0
    return 0.0


def _get_snapshot(connection: Connection, bout_id: int, fighter_id: int) -> dict[str, Any] | None:
    row = (
        connection.execute(
            select(
                FighterSnapshot.id,
                FighterSnapshot.prior_bouts_count,
                FighterSnapshot.prior_ufc_minutes,
                FighterSnapshot.days_since_last_fight,
                FighterSnapshot.age_years,
                FighterSnapshot.height_cm,
                FighterSnapshot.reach_cm,
                FighterSnapshot.stance,
                FighterSnapshot.current_win_streak,
                FighterSnapshot.current_loss_streak,
                FighterSnapshot.sig_str_landed_per_min,
                FighterSnapshot.sig_str_absorbed_per_min,
                FighterSnapshot.sig_str_differential_per_min,
                FighterSnapshot.sig_str_accuracy_pct,
                FighterSnapshot.sig_str_defense_proxy_pct,
                FighterSnapshot.kd_for_per_15,
                FighterSnapshot.kd_against_per_15,
                FighterSnapshot.td_landed_per_15,
                FighterSnapshot.td_accuracy_pct,
                FighterSnapshot.td_absorbed_per_15,
                FighterSnapshot.td_defense_proxy_pct,
                FighterSnapshot.sub_att_per_15,
                FighterSnapshot.late_vs_early_sig_str_ratio,
                FighterSnapshot.title_bout_count,
                FighterSnapshot.total_rounds_fought,
                FighterSnapshot.striking_composite_v1,
                FighterSnapshot.offensive_grappling_composite_v1,
                FighterSnapshot.defensive_grappling_composite_v1,
            )
            .where(FighterSnapshot.bout_id == bout_id, FighterSnapshot.fighter_id == fighter_id)
            .limit(1)
        )
        .mappings()
        .first()
    )
    return dict(row) if row is not None else None


def build_training_features() -> dict[str, int]:
    eligible = list_modeling_eligible_bouts()
    engine = get_engine()
    created = 0
    updated = 0
    skipped = 0
    failed = 0

    for bout in eligible:
        bout_id = int(bout["bout_id"])
        fighter_a_id = int(bout["fighter_a_id"])
        fighter_b_id = int(bout["fighter_b_id"])
        winner_id = int(bout["winner_fighter_id"])

        if winner_id not in {fighter_a_id, fighter_b_id}:
            skipped += 1
            continue

        try:
            with engine.begin() as connection:
                snap_a = _get_snapshot(connection, bout_id=bout_id, fighter_id=fighter_a_id)
                snap_b = _get_snapshot(connection, bout_id=bout_id, fighter_id=fighter_b_id)

                if snap_a is None or snap_b is None:
                    skipped += 1
                    continue

                label = 1 if winner_id == fighter_a_id else 0
                a_low = bool(
                    int(snap_a["prior_bouts_count"]) < 3
                    or float(snap_a["prior_ufc_minutes"]) < 30.0
                )
                b_low = bool(
                    int(snap_b["prior_bouts_count"]) < 3
                    or float(snap_b["prior_ufc_minutes"]) < 30.0
                )

                row: dict[str, Any] = {
                    "bout_id": bout_id,
                    "event_id": int(bout["event_id"]),
                    "event_date": bout["event_date"],
                    "fighter_a_id": fighter_a_id,
                    "fighter_b_id": fighter_b_id,
                    "label_fighter_a_win": label,
                    "fighter_a_prior_bouts_count": int(snap_a["prior_bouts_count"]),
                    "fighter_b_prior_bouts_count": int(snap_b["prior_bouts_count"]),
                    "fighter_a_prior_ufc_minutes": float(snap_a["prior_ufc_minutes"]),
                    "fighter_b_prior_ufc_minutes": float(snap_b["prior_ufc_minutes"]),
                    "age_diff": _diff(snap_a["age_years"], snap_b["age_years"]),
                    "height_cm_diff": _diff(snap_a["height_cm"], snap_b["height_cm"]),
                    "reach_cm_diff": _diff(snap_a["reach_cm"], snap_b["reach_cm"]),
                    "prior_bouts_count_diff": _diff(
                        snap_a["prior_bouts_count"], snap_b["prior_bouts_count"]
                    ),
                    "prior_ufc_minutes_diff": _diff(
                        snap_a["prior_ufc_minutes"], snap_b["prior_ufc_minutes"]
                    ),
                    "days_since_last_fight_diff": _diff(
                        snap_a["days_since_last_fight"], snap_b["days_since_last_fight"]
                    ),
                    "win_streak_diff": _diff(
                        snap_a["current_win_streak"], snap_b["current_win_streak"]
                    ),
                    "loss_streak_diff": _diff(
                        snap_a["current_loss_streak"], snap_b["current_loss_streak"]
                    ),
                    "sig_str_landed_per_min_diff": _diff(
                        snap_a["sig_str_landed_per_min"], snap_b["sig_str_landed_per_min"]
                    ),
                    "sig_str_absorbed_per_min_diff": _diff(
                        snap_a["sig_str_absorbed_per_min"], snap_b["sig_str_absorbed_per_min"]
                    ),
                    "sig_str_differential_per_min_diff": _diff(
                        snap_a["sig_str_differential_per_min"],
                        snap_b["sig_str_differential_per_min"],
                    ),
                    "sig_str_accuracy_pct_diff": _diff(
                        snap_a["sig_str_accuracy_pct"], snap_b["sig_str_accuracy_pct"]
                    ),
                    "kd_for_per_15_diff": _diff(snap_a["kd_for_per_15"], snap_b["kd_for_per_15"]),
                    "kd_against_per_15_diff": _diff(
                        snap_a["kd_against_per_15"], snap_b["kd_against_per_15"]
                    ),
                    "td_landed_per_15_diff": _diff(
                        snap_a["td_landed_per_15"], snap_b["td_landed_per_15"]
                    ),
                    "td_accuracy_pct_diff": _diff(
                        snap_a["td_accuracy_pct"], snap_b["td_accuracy_pct"]
                    ),
                    "td_absorbed_per_15_diff": _diff(
                        snap_a["td_absorbed_per_15"], snap_b["td_absorbed_per_15"]
                    ),
                    "td_defense_proxy_pct_diff": _diff(
                        snap_a["td_defense_proxy_pct"], snap_b["td_defense_proxy_pct"]
                    ),
                    "sub_att_per_15_diff": _diff(
                        snap_a["sub_att_per_15"], snap_b["sub_att_per_15"]
                    ),
                    "late_vs_early_sig_str_ratio_diff": _diff(
                        snap_a["late_vs_early_sig_str_ratio"], snap_b["late_vs_early_sig_str_ratio"]
                    ),
                    "title_bout_count_diff": _diff(
                        snap_a["title_bout_count"], snap_b["title_bout_count"]
                    ),
                    "total_rounds_fought_diff": _diff(
                        snap_a["total_rounds_fought"], snap_b["total_rounds_fought"]
                    ),
                    "striking_composite_v1_diff": _diff(
                        snap_a["striking_composite_v1"], snap_b["striking_composite_v1"]
                    ),
                    "offensive_grappling_composite_v1_diff": _diff(
                        snap_a["offensive_grappling_composite_v1"],
                        snap_b["offensive_grappling_composite_v1"],
                    ),
                    "defensive_grappling_composite_v1_diff": _diff(
                        snap_a["defensive_grappling_composite_v1"],
                        snap_b["defensive_grappling_composite_v1"],
                    ),
                    "a_td_offense_x_b_td_defense": _round(
                        _to_float(snap_a["td_landed_per_15"])
                        * _to_float(snap_b["td_defense_proxy_pct"])
                    ),
                    "b_td_offense_x_a_td_defense": _round(
                        _to_float(snap_b["td_landed_per_15"])
                        * _to_float(snap_a["td_defense_proxy_pct"])
                    ),
                    "a_striking_x_b_striking_defense": _round(
                        _to_float(snap_a["sig_str_landed_per_min"])
                        * _to_float(snap_b["sig_str_defense_proxy_pct"])
                    ),
                    "b_striking_x_a_striking_defense": _round(
                        _to_float(snap_b["sig_str_landed_per_min"])
                        * _to_float(snap_a["sig_str_defense_proxy_pct"])
                    ),
                    "reach_diff_x_stance_open_flag": _reach_stance_interaction(snap_a, snap_b),
                    "either_low_sample_flag": bool(a_low or b_low),
                    "both_low_sample_flag": bool(a_low and b_low),
                    "fighter_a_debut_flag": bool(int(snap_a["prior_bouts_count"]) == 0),
                    "fighter_b_debut_flag": bool(int(snap_b["prior_bouts_count"]) == 0),
                }

                existing_id = connection.execute(
                    select(BoutTrainingFeature.id)
                    .where(BoutTrainingFeature.bout_id == bout_id)
                    .limit(1)
                ).scalar_one_or_none()
                if existing_id is None:
                    connection.execute(insert(BoutTrainingFeature).values(**row))
                    created += 1
                else:
                    connection.execute(
                        update(BoutTrainingFeature)
                        .where(BoutTrainingFeature.id == int(existing_id))
                        .values(**row)
                    )
                    updated += 1
        except Exception as exc:
            failed += 1
            print(f"BUILD_TRAINING_FEATURES_FAILURE bout_id={bout_id} error={exc}", file=sys.stderr)

    return {
        "eligible_bouts_seen": len(eligible),
        "feature_rows_created": created,
        "feature_rows_updated": updated,
        "skipped": skipped,
        "failed": failed,
    }


def export_training_features_csv(path: str = "artifacts/training_features.csv") -> str:
    engine = get_engine()
    with engine.connect() as connection:
        rows = list(
            connection.execute(
                select(BoutTrainingFeature.__table__).order_by(BoutTrainingFeature.event_date.asc())
            ).mappings()
        )

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text("")
        return str(output_path)

    fieldnames = list(rows[0].keys())

    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            payload = {name: row[name] for name in fieldnames}
            writer.writerow(payload)

    return str(output_path)
