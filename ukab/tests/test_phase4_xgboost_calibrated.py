from __future__ import annotations

import csv
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from pytest import MonkeyPatch
from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.sql.base import Executable

import ukab.app.services.phase4_dataset as dataset_module
import ukab.app.services.phase4_xgboost_calibrated as calibrated_module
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


def _seed_dataset(connection: Connection, n: int = 30) -> None:
    fighter_ids = [
        _inserted_id(connection, insert(Fighter).values(full_name=f"CF{i}")) for i in range(10)
    ]
    base_day = date(2014, 1, 1)
    for i in range(n):
        event_id = _inserted_id(
            connection,
            insert(Event).values(name=f"CE{i}", event_date=base_day + timedelta(days=i)),
        )
        a_id = fighter_ids[i % len(fighter_ids)]
        b_id = fighter_ids[(i + 1) % len(fighter_ids)]
        winner_id = a_id if i % 2 == 0 else b_id
        label = 1 if winner_id == a_id else 0
        bout_id = _inserted_id(
            connection,
            insert(Bout).values(
                event_id=event_id,
                fighter_a_id=a_id,
                fighter_b_id=b_id,
                weight_class="Middleweight",
                is_title_fight=False,
                winner_fighter_id=winner_id,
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
                label_fighter_a_win=label,
                fighter_a_prior_bouts_count=i + 2,
                fighter_b_prior_bouts_count=i + 1,
                fighter_a_prior_ufc_minutes=float((i + 2) * 10),
                fighter_b_prior_ufc_minutes=float((i + 1) * 10),
                sig_str_landed_per_min_diff=float((-1) ** i * (i + 1)),
                striking_composite_v1_diff=float((-1) ** (i + 1) * (i + 0.3)),
                offensive_grappling_composite_v1_diff=float((i % 3) - 1),
                defensive_grappling_composite_v1_diff=float((i % 5) - 2),
                a_td_offense_x_b_td_defense=float(i + 0.5),
                b_td_offense_x_a_td_defense=float(i + 1.5),
                a_striking_x_b_striking_defense=float(i + 2.5),
                b_striking_x_a_striking_defense=float(i + 3.5),
                either_low_sample_flag=bool(i < 3),
                both_low_sample_flag=bool(i < 2),
                fighter_a_debut_flag=bool(i == 0),
                fighter_b_debut_flag=False,
            )
        )


def test_train_cal_test_split_has_no_overlap() -> None:
    rows = [
        {"bout_id": i, "event_date": date(2021, 1, i + 1), "label_model_fighter_a_win": i % 2}
        for i in range(20)
    ]
    train, cal, test = dataset_module.split_rows_train_cal_test(rows, 0.6, 0.2)
    assert {r["bout_id"] for r in train}.isdisjoint({r["bout_id"] for r in cal})
    assert {r["bout_id"] for r in train}.isdisjoint({r["bout_id"] for r in test})
    assert {r["bout_id"] for r in cal}.isdisjoint({r["bout_id"] for r in test})
    assert train[-1]["event_date"] <= cal[0]["event_date"] <= test[0]["event_date"]


def test_reliability_bins_shape() -> None:
    probs = np.array([0.1, 0.2, 0.8, 0.9], dtype=float)
    labels = np.array([0, 0, 1, 1], dtype=int)
    rows, ece, mce = calibrated_module._reliability_rows(probs=probs, labels=labels, n_bins=4)
    assert len(rows) == 4
    assert all("count" in row and "observed_win_rate" in row for row in rows)
    assert ece >= 0.0
    assert mce >= 0.0


def test_xgboost_calibrated_smoke_isotonic_and_sigmoid(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    engine = _setup_engine()
    monkeypatch.setattr(dataset_module, "get_engine", lambda: engine)
    with engine.begin() as connection:
        _seed_dataset(connection, n=36)

    class FakeXGBClassifier:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def fit(self, x: Any, y: Any) -> "FakeXGBClassifier":
            self._w = np.linspace(0.2, 1.0, x.shape[1])
            return self

        def predict_proba(self, x: Any) -> np.ndarray:
            scores = x @ self._w / max(1.0, float(x.shape[1]))
            probs = 1.0 / (1.0 + np.exp(-0.02 * scores))
            return np.column_stack([1.0 - probs, probs])

        def save_model(self, path: str | Path) -> None:
            Path(path).write_text("{\"fake\": true}", encoding="utf-8")

    monkeypatch.setattr(calibrated_module, "_get_xgb_classifier", lambda: FakeXGBClassifier)

    for method in ("isotonic", "sigmoid"):
        out_dir = tmp_path / f"cal_{method}"
        result = calibrated_module.train_xgboost_calibrated(
            calibrated_module.XGBoostCalibratedTrainOptions(
                start_date=date(2013, 1, 1),
                end_date=None,
                output_dir=str(out_dir),
                overwrite=True,
                calibration_method=method,
                train_frac=0.6,
                calibration_frac=0.2,
                n_estimators=50,
                learning_rate=0.05,
                max_depth=3,
            )
        )
        assert Path(result["metrics_path"]).exists()
        assert Path(result["base_model_path"]).exists()
        assert Path(result["calibrator_path"]).exists()
        assert (out_dir / "imputer.joblib").exists()
        assert Path(result["predictions_examples_path"]).exists()
        assert Path(result["predictions_bout_level_path"]).exists()
        assert Path(result["report_path"]).exists()

        metrics = json.loads(Path(result["metrics_path"]).read_text(encoding="utf-8"))
        assert "raw_test_metrics_examples" in metrics
        assert "calibrated_test_metrics_examples" in metrics
        assert "raw_test_metrics_bout_level" in metrics
        assert "calibrated_test_metrics_bout_level" in metrics

        with Path(result["predictions_examples_path"]).open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows
        assert "raw_probability_model_fighter_a_win" in rows[0]
        assert "calibrated_probability_model_fighter_a_win" in rows[0]
        raw_p = float(rows[0]["raw_probability_model_fighter_a_win"])
        cal_p = float(rows[0]["calibrated_probability_model_fighter_a_win"])
        assert 0.0 <= raw_p <= 1.0
        assert 0.0 <= cal_p <= 1.0

        rel_raw = out_dir / "reliability_examples_raw.csv"
        rel_cal = out_dir / "reliability_examples_calibrated.csv"
        assert rel_raw.exists()
        assert rel_cal.exists()
