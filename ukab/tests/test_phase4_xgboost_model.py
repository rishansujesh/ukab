from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from pytest import MonkeyPatch
from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.sql.base import Executable

import ukab.app.services.phase4_dataset as dataset_module
import ukab.app.services.phase4_xgboost_model as xgb_module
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
        _inserted_id(connection, insert(Fighter).values(full_name=f"XF{i}")) for i in range(8)
    ]
    base_day = date(2014, 1, 1)
    for i in range(n):
        event_id = _inserted_id(
            connection,
            insert(Event).values(name=f"XE{i}", event_date=base_day + timedelta(days=i)),
        )
        a_id = fighter_ids[i % len(fighter_ids)]
        b_id = fighter_ids[(i + 1) % len(fighter_ids)]
        bout_id = _inserted_id(
            connection,
            insert(Bout).values(
                event_id=event_id,
                fighter_a_id=a_id,
                fighter_b_id=b_id,
                weight_class="Welterweight",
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


def test_dataset_mirroring_positive_rates_and_no_leakage() -> None:
    rows = [
        {
            "bout_id": i,
            "event_date": date(2020, 1, i),
            "label_model_fighter_a_win": 1,
            "fighter_a_prior_bouts_count": 2,
            "fighter_b_prior_bouts_count": 1,
            "fighter_a_prior_ufc_minutes": 20.0,
            "fighter_b_prior_ufc_minutes": 10.0,
            "fighter_a_debut_flag": False,
            "fighter_b_debut_flag": True,
            "a_td_offense_x_b_td_defense": 1.0,
            "b_td_offense_x_a_td_defense": 0.5,
            "a_striking_x_b_striking_defense": 1.2,
            "b_striking_x_a_striking_defense": 0.7,
            "sig_str_landed_per_min_diff": 1.0,
            "was_flipped_from_canonical": False,
        }
        for i in range(1, 11)
    ]
    train_bouts, test_bouts = dataset_module.split_rows(rows, 0.2)
    train_ex = dataset_module.build_pairwise_examples(train_bouts)
    test_ex = dataset_module.build_pairwise_examples(test_bouts)
    assert {r["bout_id"] for r in train_ex}.isdisjoint({r["bout_id"] for r in test_ex})
    train_y = [int(r["label_model_fighter_a_win"]) for r in train_ex]
    test_y = [int(r["label_model_fighter_a_win"]) for r in test_ex]
    assert sum(train_y) * 2 == len(train_y)
    assert sum(test_y) * 2 == len(test_y)


def test_feature_selection_excludes_ids_and_label() -> None:
    cols = dataset_module.feature_columns()
    for col in ["id", "bout_id", "event_id", "fighter_a_id", "fighter_b_id", "event_date"]:
        assert col not in cols
    assert "label_fighter_a_win" not in cols


def test_xgboost_training_smoke_and_artifacts(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    engine = _setup_engine()
    monkeypatch.setattr(dataset_module, "get_engine", lambda: engine)
    with engine.begin() as connection:
        _seed_dataset(connection, n=24)

    class FakeXGBClassifier:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            self.feature_importances_: list[float] = []

        def fit(self, x: Any, y: Any) -> "FakeXGBClassifier":
            self.feature_importances_ = [1.0 / x.shape[1]] * x.shape[1]
            self._y = y
            return self

        def predict_proba(self, x: Any) -> Any:
            probs = []
            for row in x:
                score = float(row[0]) if row.size else 0.0
                p = 1.0 / (1.0 + (2.718281828 ** (-0.01 * score)))
                probs.append([1.0 - p, p])
            import numpy as np

            return np.array(probs)

        def save_model(self, path: str | Path) -> None:
            Path(path).write_text("{\"fake\": true}", encoding="utf-8")

    monkeypatch.setattr(xgb_module, "_get_xgb_classifier", lambda: FakeXGBClassifier)
    out_dir = tmp_path / "xgb"
    result = xgb_module.train_xgboost_baseline(
        xgb_module.XGBoostTrainOptions(
            start_date=date(2013, 1, 1),
            end_date=None,
            test_size=0.2,
            output_dir=str(out_dir),
            overwrite=True,
            n_estimators=50,
            learning_rate=0.05,
            max_depth=3,
        )
    )
    assert result["pairwise_mirroring_enabled"] is True
    assert abs(float(result["train_positive_rate"]) - 0.5) < 1e-9
    assert abs(float(result["test_positive_rate"]) - 0.5) < 1e-9
    assert Path(result["metrics_path"]).exists()
    assert Path(result["model_path"]).exists()
    assert Path(result["predictions_examples_path"]).exists()
    assert Path(result["predictions_bout_level_path"]).exists()
    assert Path(result["report_path"]).exists()
    metrics = json.loads(Path(result["metrics_path"]).read_text(encoding="utf-8"))
    assert "test_metrics_examples" in metrics
    assert "test_metrics_bout_level" in metrics
    assert "top_feature_importances" in metrics
    with Path(result["predictions_bout_level_path"]).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and "p_model_fighter_a_win_symmetry_adjusted" in rows[0]
