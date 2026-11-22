from __future__ import annotations

from sqlalchemy import case, extract, func, select

from ukab.app.core.sa_db import get_engine
from ukab.app.models.bout import Bout
from ukab.app.models.bout_training_feature import BoutTrainingFeature
from ukab.app.models.event import Event
from ukab.app.models.fighter import Fighter
from ukab.app.models.fighter_snapshot import FighterSnapshot
from ukab.app.services.modeling_eligibility import summarize_modeling_eligible_bouts


def summarize_training_dataset() -> dict[str, object]:
    engine = get_engine()
    eligibility = summarize_modeling_eligible_bouts()
    with engine.connect() as connection:
        total_fighters = int(
            connection.execute(select(func.count()).select_from(Fighter)).scalar_one()
        )
        total_events = int(connection.execute(select(func.count()).select_from(Event)).scalar_one())
        total_bouts = int(connection.execute(select(func.count()).select_from(Bout)).scalar_one())
        women_bouts = int(
            connection.execute(
                select(func.count())
                .select_from(Bout)
                .where(func.lower(func.coalesce(Bout.weight_class, "")).like("women%"))
            ).scalar_one()
        )
        fighter_snapshots = int(
            connection.execute(select(func.count()).select_from(FighterSnapshot)).scalar_one()
        )
        training_feature_rows = int(
            connection.execute(select(func.count()).select_from(BoutTrainingFeature)).scalar_one()
        )
        event_date_min = connection.execute(select(func.min(Event.event_date))).scalar_one()
        event_date_max = connection.execute(select(func.max(Event.event_date))).scalar_one()
        eligible_event_date_min = connection.execute(
            select(func.min(BoutTrainingFeature.event_date))
        ).scalar_one()
        eligible_event_date_max = connection.execute(
            select(func.max(BoutTrainingFeature.event_date))
        ).scalar_one()
        training_rows_with_a_prior_bout = int(
            connection.execute(
                select(func.count())
                .select_from(BoutTrainingFeature)
                .where(BoutTrainingFeature.fighter_a_prior_bouts_count > 0)
            ).scalar_one()
        )
        training_rows_with_b_prior_bout = int(
            connection.execute(
                select(func.count())
                .select_from(BoutTrainingFeature)
                .where(BoutTrainingFeature.fighter_b_prior_bouts_count > 0)
            ).scalar_one()
        )
        training_rows_with_both_prior_bouts = int(
            connection.execute(
                select(func.count())
                .select_from(BoutTrainingFeature)
                .where(BoutTrainingFeature.fighter_a_prior_bouts_count > 0)
                .where(BoutTrainingFeature.fighter_b_prior_bouts_count > 0)
            ).scalar_one()
        )
        training_rows_with_either_debut = int(
            connection.execute(
                select(func.count())
                .select_from(BoutTrainingFeature)
                .where(
                    BoutTrainingFeature.fighter_a_debut_flag.is_(True)
                    | BoutTrainingFeature.fighter_b_debut_flag.is_(True)
                )
            ).scalar_one()
        )
        training_rows_with_nonzero_striking_diff = int(
            connection.execute(
                select(func.count())
                .select_from(BoutTrainingFeature)
                .where(BoutTrainingFeature.striking_composite_v1_diff != 0)
            ).scalar_one()
        )
        training_rows_with_nonzero_grappling_diff = int(
            connection.execute(
                select(func.count())
                .select_from(BoutTrainingFeature)
                .where(
                    (BoutTrainingFeature.offensive_grappling_composite_v1_diff != 0)
                    | (BoutTrainingFeature.defensive_grappling_composite_v1_diff != 0)
                )
            ).scalar_one()
        )
        duplicate_bouts_by_ufcstats_id = int(
            connection.execute(
                select(func.count())
                .select_from(
                    select(Bout.ufcstats_id)
                    .where(Bout.ufcstats_id.is_not(None))
                    .group_by(Bout.ufcstats_id)
                    .having(func.count() > 1)
                    .subquery()
                )
            ).scalar_one()
        )
        duplicate_snapshots = int(
            connection.execute(
                select(func.count())
                .select_from(
                    select(FighterSnapshot.bout_id, FighterSnapshot.fighter_id)
                    .group_by(FighterSnapshot.bout_id, FighterSnapshot.fighter_id)
                    .having(func.count() > 1)
                    .subquery()
                )
            ).scalar_one()
        )
        duplicate_training_feature_rows = int(
            connection.execute(
                select(func.count())
                .select_from(
                    select(BoutTrainingFeature.bout_id)
                    .group_by(BoutTrainingFeature.bout_id)
                    .having(func.count() > 1)
                    .subquery()
                )
            ).scalar_one()
        )
        both_prior_expr = case(
            (
                (BoutTrainingFeature.fighter_a_prior_bouts_count > 0)
                & (BoutTrainingFeature.fighter_b_prior_bouts_count > 0),
                1.0,
            ),
            else_=0.0,
        )
        nonzero_strike_expr = case(
            (BoutTrainingFeature.striking_composite_v1_diff != 0, 1.0),
            else_=0.0,
        )

        year_rows = connection.execute(
            select(
                extract("year", BoutTrainingFeature.event_date).label("event_year"),
                func.count().label("eligible_bouts"),
                func.avg(BoutTrainingFeature.fighter_a_prior_bouts_count).label("avg_a_prior"),
                func.avg(BoutTrainingFeature.fighter_b_prior_bouts_count).label("avg_b_prior"),
                (100.0 * func.avg(both_prior_expr)).label("pct_both_prior"),
                (100.0 * func.avg(nonzero_strike_expr)).label("pct_nonzero_striking_diff"),
            )
            .group_by(extract("year", BoutTrainingFeature.event_date))
            .order_by(extract("year", BoutTrainingFeature.event_date))
        ).mappings()
        by_year = [dict(row) for row in year_rows]

    return {
        "total_fighters": total_fighters,
        "total_events": total_events,
        "total_bouts": total_bouts,
        "completed_results": int(eligibility["completed_results"]),
        "completed_with_winner": int(eligibility["completed_with_winner"]),
        "completed_no_winner_draw_or_nc": int(eligibility["excluded_draw_or_no_winner"]),
        "incomplete_or_upcoming": int(eligibility["excluded_incomplete"]),
        "women_bouts": women_bouts,
        "eligible_bouts": int(eligibility["eligible_bouts"]),
        "fighter_snapshots": fighter_snapshots,
        "training_feature_rows": training_feature_rows,
        "event_date_min": event_date_min,
        "event_date_max": event_date_max,
        "eligible_event_date_min": eligible_event_date_min,
        "eligible_event_date_max": eligible_event_date_max,
        "training_rows_with_a_prior_bout": training_rows_with_a_prior_bout,
        "training_rows_with_b_prior_bout": training_rows_with_b_prior_bout,
        "training_rows_with_both_prior_bouts": training_rows_with_both_prior_bouts,
        "training_rows_with_either_debut": training_rows_with_either_debut,
        "training_rows_with_nonzero_striking_diff": training_rows_with_nonzero_striking_diff,
        "training_rows_with_nonzero_grappling_diff": training_rows_with_nonzero_grappling_diff,
        "duplicate_bouts_by_ufcstats_id": duplicate_bouts_by_ufcstats_id,
        "duplicate_snapshots": duplicate_snapshots,
        "duplicate_training_feature_rows": duplicate_training_feature_rows,
        "by_year": by_year,
    }
