from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from pathlib import Path

from pytest import MonkeyPatch
from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.sql.base import Executable

import ukab.app.services.phase4_baseline_model as baseline_module
import ukab.app.services.phase4_dataset as dataset_module
from ukab.app.models import Base
from ukab.app.models.bout import Bout
from ukab.app.models.bout_training_feature import BoutTrainingFeature
from ukab.app.models.event import Event
from ukab.app.models.fighter import Fighter


def _setup_engine() -> Engine:
    engine = create_engine("sqlite+pysqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    return engine


def _inserted_id(connection: Connection, stmt: Executable) -> int:
    result = connection.execute(stmt)
    pk = result.inserted_primary_key
    if not pk or pk[0] is None or not isinstance(pk[0], int):
        raise AssertionError("expected inserted integer pk")
    return int(pk[0])


def _seed_dataset(connection: Connection, n: int = 20) -> None:
    fighter_ids = [
        _inserted_id(connection, insert(Fighter).values(full_name=f"Fighter {i}"))
        for i in range(6)
    ]
    base_day = date(2014, 1, 1)
    for i in range(n):
        event_id = _inserted_id(
            connection,
            insert(Event).values(name=f"E{i}", event_date=base_day + timedelta(days=i)),
        )
        # winner-biased canonical: fighter_a always winner
        a_id = fighter_ids[(i + 1) % len(fighter_ids)]
        b_id = fighter_ids[i % len(fighter_ids)]
        bout_id = _inserted_id(
            connection,
            insert(Bout).values(
                event_id=event_id,
                fighter_a_id=a_id,
                fighter_b_id=b_id,
                weight_class="Lightweight",
                is_title_fight=False,
                winner_fighter_id=a_id,
                round_ended=3,
                time_ended_seconds=300,
            ),
        )
        connection.execute(
            insert(BoutTrainingFeature).values(
                bout_id=bout_id,
                event_id=event_id,
                event_date=base_day + timedelta(days=i),
                fighter_a_id=a_id,
                fighter_b_id=b_id,
                label_fighter_a_win=1,
                fighter_a_prior_bouts_count=i + 1,
                fighter_b_prior_bouts_count=i,
                fighter_a_prior_ufc_minutes=float((i + 1) * 10),
                fighter_b_prior_ufc_minutes=float(i * 10),
                sig_str_landed_per_min_diff=float(i + 1),
                striking_composite_v1_diff=float(i + 1),
                a_td_offense_x_b_td_defense=float(i + 0.5),
                b_td_offense_x_a_td_defense=float(i + 1.5),
                a_striking_x_b_striking_defense=float(i + 2.5),
                b_striking_x_a_striking_defense=float(i + 3.5),
                either_low_sample_flag=bool(i < 2),
                both_low_sample_flag=bool(i < 1),
                fighter_a_debut_flag=bool(i == 0),
                fighter_b_debut_flag=False,
            )
        )


def test_neutral_orientation_flip_transform() -> None:
    row = {
        "canonical_fighter_a_name": "Zed Alpha",
        "canonical_fighter_b_name": "Ann Beta",
        "canonical_fighter_a_id": 10,
        "canonical_fighter_b_id": 20,
        "label_fighter_a_win": 1,
        "fighter_a_prior_bouts_count": 8,
        "fighter_b_prior_bouts_count": 3,
        "fighter_a_prior_ufc_minutes": 80.0,
        "fighter_b_prior_ufc_minutes": 30.0,
        "fighter_a_debut_flag": False,
        "fighter_b_debut_flag": True,
        "either_low_sample_flag": True,
        "both_low_sample_flag": False,
        "a_td_offense_x_b_td_defense": 1.2,
        "b_td_offense_x_a_td_defense": 0.8,
        "a_striking_x_b_striking_defense": 0.5,
        "b_striking_x_a_striking_defense": 0.9,
        "sig_str_landed_per_min_diff": 3.0,
    }
    neutral = dataset_module._neutralize_row(row, cols=["sig_str_landed_per_min_diff"])
    assert neutral["was_flipped_from_canonical"] is True
    assert neutral["model_fighter_a_name"] == "Ann Beta"
    assert neutral["label_model_fighter_a_win"] == 0
    assert neutral["sig_str_landed_per_min_diff"] == -3.0
    assert neutral["fighter_a_prior_bouts_count"] == 3
    assert neutral["fighter_b_prior_bouts_count"] == 8
    assert neutral["a_td_offense_x_b_td_defense"] == 0.8
    assert neutral["b_td_offense_x_a_td_defense"] == 1.2
    assert neutral["either_low_sample_flag"] is True


def test_neutral_orientation_no_flip_transform() -> None:
    row = {
        "canonical_fighter_a_name": "Ann Beta",
        "canonical_fighter_b_name": "Zed Alpha",
        "canonical_fighter_a_id": 10,
        "canonical_fighter_b_id": 20,
        "label_fighter_a_win": 1,
    }
    neutral = dataset_module._neutralize_row(row, cols=[])
    assert neutral["was_flipped_from_canonical"] is False
    assert neutral["label_model_fighter_a_win"] == 1
    assert neutral["model_fighter_a_name"] == "Ann Beta"


def test_baseline_training_smoke_and_outputs(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    engine = _setup_engine()
    monkeypatch.setattr(dataset_module, "get_engine", lambda: engine)
    with engine.begin() as connection:
        _seed_dataset(connection, n=20)

    out_dir = tmp_path / "baseline"
    result = baseline_module.train_baseline_logistic(
        baseline_module.BaselineTrainOptions(
            start_date=date(2013, 1, 1),
            end_date=None,
            test_size=0.2,
            output_dir=str(out_dir),
            overwrite=True,
        )
    )
    assert result["neutral_orientation_enabled"] is True
    assert abs(float(result["train_positive_rate"]) - 0.5) < 1e-9
    assert abs(float(result["test_positive_rate"]) - 0.5) < 1e-9
    assert Path(result["metrics_path"]).exists()
    assert Path(result["predictions_examples_path"]).exists()
    assert Path(result["predictions_bout_level_path"]).exists()
    metrics = json.loads(Path(result["metrics_path"]).read_text(encoding="utf-8"))
    assert "label_balance_diagnostics" in metrics
    with Path(result["predictions_bout_level_path"]).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and "label_model_fighter_a_win" in rows[0]
