from __future__ import annotations

from datetime import date

from pytest import MonkeyPatch
from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Engine

import ukab.app.services.modeling_eligibility as eligibility_module
import ukab.app.services.training_dataset_summary as summary_module
from ukab.app.models import Base
from ukab.app.models.bout import Bout
from ukab.app.models.bout_training_feature import BoutTrainingFeature
from ukab.app.models.event import Event
from ukab.app.models.fighter import Fighter


def _setup_engine() -> Engine:
    engine = create_engine("sqlite+pysqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    return engine


def test_summary_excludes_women_and_no_winner_rows(monkeypatch: MonkeyPatch) -> None:
    engine = _setup_engine()
    monkeypatch.setattr(eligibility_module, "get_engine", lambda: engine)
    monkeypatch.setattr(summary_module, "get_engine", lambda: engine)

    with engine.begin() as connection:
        connection.execute(insert(Fighter).values(full_name="A"))
        connection.execute(insert(Fighter).values(full_name="B"))
        connection.execute(insert(Fighter).values(full_name="C"))
        connection.execute(insert(Fighter).values(full_name="D"))
        connection.execute(insert(Event).values(name="E", event_date=date(2025, 1, 1)))
        connection.execute(insert(Event).values(name="E2", event_date=date(2025, 1, 2)))
        connection.execute(
            insert(Bout).values(
                event_id=1,
                fighter_a_id=1,
                fighter_b_id=2,
                weight_class="Lightweight",
                is_title_fight=False,
                winner_fighter_id=1,
                round_ended=3,
                time_ended_seconds=300,
            )
        )
        connection.execute(
            insert(Bout).values(
                event_id=2,
                fighter_a_id=3,
                fighter_b_id=4,
                weight_class="Women's Flyweight",
                is_title_fight=False,
                winner_fighter_id=3,
                round_ended=3,
                time_ended_seconds=300,
            )
        )
        connection.execute(
            insert(Bout).values(
                event_id=2,
                fighter_a_id=1,
                fighter_b_id=3,
                weight_class="Featherweight",
                is_title_fight=False,
                winner_fighter_id=None,
                round_ended=3,
                time_ended_seconds=300,
            )
        )
        connection.execute(
            insert(BoutTrainingFeature).values(
                bout_id=1,
                event_id=1,
                event_date=date(2025, 1, 1),
                fighter_a_id=1,
                fighter_b_id=2,
                label_fighter_a_win=1,
                fighter_a_prior_bouts_count=0,
                fighter_b_prior_bouts_count=0,
                fighter_a_prior_ufc_minutes=0,
                fighter_b_prior_ufc_minutes=0,
                striking_composite_v1_diff=0,
                offensive_grappling_composite_v1_diff=0,
                defensive_grappling_composite_v1_diff=0,
                either_low_sample_flag=True,
                both_low_sample_flag=True,
                fighter_a_debut_flag=True,
                fighter_b_debut_flag=True,
            )
        )

    summary = summary_module.summarize_training_dataset()
    assert summary["eligible_bouts"] == 1
    assert summary["completed_no_winner_draw_or_nc"] == 1
    assert summary["women_bouts"] == 1
    assert summary["duplicate_training_feature_rows"] == 0
