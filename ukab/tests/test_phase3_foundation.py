from __future__ import annotations

from datetime import date

from pytest import MonkeyPatch
from sqlalchemy import create_engine, insert, select
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.sql.base import Executable

import ukab.app.services.modeling_eligibility as eligibility_module
import ukab.app.services.phase3_snapshots as snapshots_module
import ukab.app.services.phase3_training_features as features_module
from ukab.app.models import Base
from ukab.app.models.bout import Bout
from ukab.app.models.bout_training_feature import BoutTrainingFeature
from ukab.app.models.event import Event
from ukab.app.models.fight_stats_totals import FightStatsTotals
from ukab.app.models.fighter import Fighter
from ukab.app.models.fighter_snapshot import FighterSnapshot


def _setup_engine() -> Engine:
    engine = create_engine("sqlite+pysqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    return engine


def _exec_insert_id(connection: Connection, statement: Executable) -> int:
    result = connection.execute(statement)
    primary_key = result.inserted_primary_key
    if not primary_key or primary_key[0] is None:
        raise AssertionError("Expected inserted primary key.")
    if not isinstance(primary_key[0], int):
        raise AssertionError("Expected integer inserted primary key.")
    return primary_key[0]


def _insert_fighter(connection: Connection, name: str) -> int:
    return _exec_insert_id(
        connection,
        insert(Fighter).values(
            full_name=name,
            ufcstats_id=None,
            height_cm=180,
            weight_lb=170,
            reach_cm=185,
            stance="Orthodox",
            dob=date(1995, 1, 1),
        ),
    )


def _insert_event(connection: Connection, name: str, d: date) -> int:
    return _exec_insert_id(
        connection, insert(Event).values(ufcstats_id=None, name=name, event_date=d, location=None)
    )


def test_eligibility_filter_rules(monkeypatch: MonkeyPatch) -> None:
    engine = _setup_engine()
    monkeypatch.setattr(eligibility_module, "get_engine", lambda: engine)
    with engine.begin() as connection:
        f1 = _insert_fighter(connection, "A")
        f2 = _insert_fighter(connection, "B")
        f3 = _insert_fighter(connection, "C")
        e1 = _insert_event(connection, "E1", date(2025, 1, 1))
        e2 = _insert_event(connection, "E2", date(2025, 1, 2))
        e3 = _insert_event(connection, "E3", date(2025, 1, 3))
        e4 = _insert_event(connection, "E4", date(2025, 1, 4))

        connection.execute(
            insert(Bout).values(
                ufcstats_id="m1",
                event_id=e1,
                fighter_a_id=f1,
                fighter_b_id=f2,
                weight_class="Lightweight",
                is_title_fight=False,
                winner_fighter_id=f1,
                method="U-DEC",
                round_ended=3,
                time_ended_seconds=300,
            )
        )
        connection.execute(
            insert(Bout).values(
                ufcstats_id="w1",
                event_id=e2,
                fighter_a_id=f1,
                fighter_b_id=f3,
                weight_class="Women's Strawweight",
                is_title_fight=False,
                winner_fighter_id=f3,
                method="U-DEC",
                round_ended=3,
                time_ended_seconds=300,
            )
        )
        connection.execute(
            insert(Bout).values(
                ufcstats_id="d1",
                event_id=e3,
                fighter_a_id=f2,
                fighter_b_id=f3,
                weight_class="Featherweight",
                is_title_fight=False,
                winner_fighter_id=None,
                method="M-DEC",
                round_ended=3,
                time_ended_seconds=300,
            )
        )
        connection.execute(
            insert(Bout).values(
                ufcstats_id="u1",
                event_id=e4,
                fighter_a_id=f1,
                fighter_b_id=f2,
                weight_class="Welterweight",
                is_title_fight=False,
                winner_fighter_id=None,
                method=None,
                round_ended=None,
                time_ended_seconds=None,
            )
        )

    summary = eligibility_module.summarize_modeling_eligible_bouts()
    assert summary["total_bouts"] == 4
    assert summary["completed_results"] == 3
    assert summary["completed_with_winner"] == 2
    assert summary["excluded_womens"] == 1
    assert summary["excluded_draw_or_no_winner"] == 1
    assert summary["excluded_incomplete"] == 1
    assert summary["eligible_bouts"] == 1


def test_snapshot_no_leakage_uses_only_prior_fights(monkeypatch: MonkeyPatch) -> None:
    engine = _setup_engine()
    monkeypatch.setattr(eligibility_module, "get_engine", lambda: engine)
    monkeypatch.setattr(snapshots_module, "get_engine", lambda: engine)

    with engine.begin() as connection:
        hero = _insert_fighter(connection, "Hero")
        opp1 = _insert_fighter(connection, "Opp1")
        opp2 = _insert_fighter(connection, "Opp2")
        opp3 = _insert_fighter(connection, "Opp3")
        e_prior = _insert_event(connection, "Prior", date(2025, 1, 1))
        e_target = _insert_event(connection, "Target", date(2025, 1, 10))
        e_future = _insert_event(connection, "Future", date(2025, 2, 1))

        prior_bout_id = _exec_insert_id(
            connection,
            insert(Bout).values(
                ufcstats_id="pb",
                event_id=e_prior,
                fighter_a_id=hero,
                fighter_b_id=opp1,
                weight_class="Lightweight",
                is_title_fight=False,
                winner_fighter_id=None,
                method="M-DEC",
                round_ended=3,
                time_ended_seconds=300,
            ),
        )
        target_bout_id = _exec_insert_id(
            connection,
            insert(Bout).values(
                ufcstats_id="tb",
                event_id=e_target,
                fighter_a_id=hero,
                fighter_b_id=opp2,
                weight_class="Lightweight",
                is_title_fight=False,
                winner_fighter_id=hero,
                method="U-DEC",
                round_ended=3,
                time_ended_seconds=300,
            ),
        )
        future_bout_id = _exec_insert_id(
            connection,
            insert(Bout).values(
                ufcstats_id="fb",
                event_id=e_future,
                fighter_a_id=hero,
                fighter_b_id=opp3,
                weight_class="Lightweight",
                is_title_fight=False,
                winner_fighter_id=hero,
                method="KO/TKO",
                round_ended=1,
                time_ended_seconds=60,
            ),
        )

        connection.execute(
            insert(FightStatsTotals).values(
                bout_id=prior_bout_id,
                fighter_id=hero,
                kd=1,
                sig_str_landed=30,
                sig_str_attempted=60,
                total_str_landed=40,
                total_str_attempted=80,
                td_landed=2,
                td_attempted=4,
                sub_attempts=1,
                reversals=0,
                ctrl_seconds=100,
                time_fought_seconds=None,
            )
        )
        connection.execute(
            insert(FightStatsTotals).values(
                bout_id=prior_bout_id,
                fighter_id=opp1,
                kd=0,
                sig_str_landed=10,
                sig_str_attempted=20,
                total_str_landed=12,
                total_str_attempted=22,
                td_landed=1,
                td_attempted=2,
                sub_attempts=0,
                reversals=0,
                ctrl_seconds=50,
                time_fought_seconds=None,
            )
        )
        connection.execute(
            insert(FightStatsTotals).values(
                bout_id=future_bout_id,
                fighter_id=hero,
                kd=9,
                sig_str_landed=999,
                sig_str_attempted=999,
                total_str_landed=999,
                total_str_attempted=999,
                td_landed=9,
                td_attempted=9,
                sub_attempts=9,
                reversals=0,
                ctrl_seconds=0,
                time_fought_seconds=None,
            )
        )
        connection.execute(
            insert(FightStatsTotals).values(
                bout_id=future_bout_id,
                fighter_id=opp3,
                kd=0,
                sig_str_landed=1,
                sig_str_attempted=1,
                total_str_landed=1,
                total_str_attempted=1,
                td_landed=0,
                td_attempted=0,
                sub_attempts=0,
                reversals=0,
                ctrl_seconds=0,
                time_fought_seconds=None,
            )
        )

    summary = snapshots_module.build_fighter_snapshots()
    assert summary["failed"] == 0

    with engine.connect() as connection:
        snap = (
            connection.execute(
                select(
                    FighterSnapshot.prior_bouts_count,
                    FighterSnapshot.kd_for_per_15,
                    FighterSnapshot.sig_str_landed_per_min,
                )
                .where(
                    FighterSnapshot.bout_id == target_bout_id, FighterSnapshot.fighter_id == hero
                )
                .limit(1)
            )
            .mappings()
            .first()
        )
        assert snap is not None
        assert int(snap["prior_bouts_count"]) == 1
        assert snap["kd_for_per_15"] is not None
        assert float(snap["kd_for_per_15"]) < 10.0
        assert snap["sig_str_landed_per_min"] is not None
        assert float(snap["sig_str_landed_per_min"]) < 10.0


def test_training_feature_assembly_and_idempotency(monkeypatch: MonkeyPatch) -> None:
    engine = _setup_engine()
    monkeypatch.setattr(eligibility_module, "get_engine", lambda: engine)
    monkeypatch.setattr(features_module, "get_engine", lambda: engine)
    monkeypatch.setattr(snapshots_module, "get_engine", lambda: engine)

    with engine.begin() as connection:
        fa = _insert_fighter(connection, "FA")
        fb = _insert_fighter(connection, "FB")
        ev = _insert_event(connection, "EV", date(2025, 3, 1))
        bout_id = _exec_insert_id(
            connection,
            insert(Bout).values(
                ufcstats_id="x1",
                event_id=ev,
                fighter_a_id=fa,
                fighter_b_id=fb,
                weight_class="Lightweight",
                is_title_fight=False,
                winner_fighter_id=fa,
                method="U-DEC",
                round_ended=3,
                time_ended_seconds=300,
            ),
        )
        connection.execute(
            insert(FighterSnapshot).values(
                bout_id=bout_id,
                fighter_id=fa,
                as_of_event_id=ev,
                as_of_date=date(2025, 3, 1),
                prior_bouts_count=2,
                prior_wins=1,
                prior_losses=1,
                prior_draws_or_nc=0,
                prior_ufc_minutes=20.0,
                days_since_last_fight=30,
                age_years=30.0,
                height_cm=180,
                reach_cm=185,
                weight_lb=170,
                stance="Orthodox",
                sig_str_landed_per_min=3.0,
                sig_str_attempted_per_min=6.0,
                sig_str_accuracy_pct=50.0,
                sig_str_absorbed_per_min=2.0,
                sig_str_defense_proxy_pct=60.0,
                sig_str_differential_per_min=1.0,
                kd_for_per_15=1.5,
                kd_against_per_15=0.5,
                td_landed_per_15=2.0,
                td_attempted_per_15=4.0,
                td_accuracy_pct=50.0,
                td_absorbed_per_15=1.0,
                td_defense_proxy_pct=70.0,
                sub_att_per_15=1.0,
                r1_sig_str_landed_per_min=2.0,
                r3_sig_str_landed_per_min=3.0,
                late_vs_early_sig_str_ratio=1.5,
                title_bout_count=0,
                total_rounds_fought=6,
                current_win_streak=1,
                current_loss_streak=0,
                striking_composite_v1=10.0,
                offensive_grappling_composite_v1=8.0,
                defensive_grappling_composite_v1=5.0,
            )
        )
        connection.execute(
            insert(FighterSnapshot).values(
                bout_id=bout_id,
                fighter_id=fb,
                as_of_event_id=ev,
                as_of_date=date(2025, 3, 1),
                prior_bouts_count=0,
                prior_wins=0,
                prior_losses=0,
                prior_draws_or_nc=0,
                prior_ufc_minutes=0.0,
                days_since_last_fight=None,
                age_years=28.0,
                height_cm=175,
                reach_cm=180,
                weight_lb=170,
                stance="Southpaw",
                sig_str_landed_per_min=1.0,
                sig_str_attempted_per_min=3.0,
                sig_str_accuracy_pct=33.0,
                sig_str_absorbed_per_min=4.0,
                sig_str_defense_proxy_pct=40.0,
                sig_str_differential_per_min=-3.0,
                kd_for_per_15=0.0,
                kd_against_per_15=1.5,
                td_landed_per_15=0.2,
                td_attempted_per_15=1.0,
                td_accuracy_pct=20.0,
                td_absorbed_per_15=2.0,
                td_defense_proxy_pct=30.0,
                sub_att_per_15=0.0,
                r1_sig_str_landed_per_min=1.0,
                r3_sig_str_landed_per_min=0.5,
                late_vs_early_sig_str_ratio=0.5,
                title_bout_count=0,
                total_rounds_fought=0,
                current_win_streak=0,
                current_loss_streak=0,
                striking_composite_v1=1.0,
                offensive_grappling_composite_v1=0.5,
                defensive_grappling_composite_v1=-1.0,
            )
        )

    first = features_module.build_training_features()
    second = features_module.build_training_features()
    assert first["failed"] == 0
    assert second["failed"] == 0

    with engine.connect() as connection:
        row = (
            connection.execute(
                select(
                    BoutTrainingFeature.label_fighter_a_win,
                    BoutTrainingFeature.sig_str_landed_per_min_diff,
                    BoutTrainingFeature.fighter_b_debut_flag,
                ).limit(1)
            )
            .mappings()
            .first()
        )
        assert row is not None
        assert int(row["label_fighter_a_win"]) == 1
        assert float(row["sig_str_landed_per_min_diff"]) == 2.0
    assert bool(row["fighter_b_debut_flag"]) is True


def test_snapshot_does_not_use_current_profile_aggregates(monkeypatch: MonkeyPatch) -> None:
    engine = _setup_engine()
    monkeypatch.setattr(eligibility_module, "get_engine", lambda: engine)
    monkeypatch.setattr(snapshots_module, "get_engine", lambda: engine)

    with engine.begin() as connection:
        f1 = _exec_insert_id(
            connection,
            insert(Fighter).values(
                full_name="Agg One",
                ufcstats_id="x1",
                height_cm=180,
                weight_lb=170,
                reach_cm=180,
                stance="Orthodox",
                dob=date(1990, 1, 1),
                slpm=99.0,
                td_avg=99.0,
                str_acc_pct=99.0,
            ),
        )
        f2 = _insert_fighter(connection, "Agg Two")
        ev = _insert_event(connection, "EV", date(2025, 1, 1))
        bout_id = _exec_insert_id(
            connection,
            insert(Bout).values(
                ufcstats_id="agg-bout",
                event_id=ev,
                fighter_a_id=f1,
                fighter_b_id=f2,
                weight_class="Lightweight",
                is_title_fight=False,
                winner_fighter_id=f1,
                method="U-DEC",
                round_ended=3,
                time_ended_seconds=300,
            ),
        )

    snapshots_module.build_fighter_snapshots()

    with engine.connect() as connection:
        row = (
            connection.execute(
                select(
                    FighterSnapshot.sig_str_landed_per_min, FighterSnapshot.td_landed_per_15
                ).where(
                    FighterSnapshot.bout_id == bout_id, FighterSnapshot.fighter_id == f1
                )
            )
            .mappings()
            .first()
        )
        assert row is not None
        assert float(row["sig_str_landed_per_min"] or 0.0) == 0.0
        assert float(row["td_landed_per_15"] or 0.0) == 0.0
