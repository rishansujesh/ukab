from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ukab.app.services.phase3_training_features import _diff, _reach_stance_interaction
from ukab.app.services.phase4_dataset import (
    SWAP_KEYS,
    _neutralize_row,
    mirror_row,
    split_rows_train_cal_test,
)
from ukab.app.services.phase4_ensemble import (
    EnsembleBundle,
    EnsembleOptions,
    evaluate,
    fit_bundle,
    train_ensemble,
)
from ukab.app.services.phase4_validation import event_bootstrap_intervals, walk_forward


def _rows(n: int = 72) -> list[dict[str, Any]]:
    rng = np.random.default_rng(9)
    out = []
    for i in range(n):
        delta = float(rng.normal())
        row: dict[str, Any] = {
            "bout_id": i + 1,
            "event_date": date(2018, 1, 1) + timedelta(days=i // 2),
            "model_fighter_a_id": 1,
            "model_fighter_b_id": 2,
            "model_fighter_a_name": "Ann",
            "model_fighter_b_name": "Zed",
            "label_model_fighter_a_win": int(rng.random() < 1 / (1 + np.exp(-delta))),
            "reach_diff_x_stance_open_flag": delta * 2,
            "age_diff": delta,
            "height_cm_diff": None if i % 4 == 0 else delta * 3,
            "either_low_sample_flag": i % 3 == 0,
            "both_low_sample_flag": False,
        }
        for a, b in SWAP_KEYS:
            row[a], row[b] = 2.0, 1.0
        out.append(row)
    return out


COLS = ["age_diff", "height_cm_diff", "reach_diff_x_stance_open_flag"]


def _options() -> EnsembleOptions:
    return EnsembleOptions(
        development_end=date(2018, 12, 31), seeds=(42, 73, 101), n_estimators=8, n_jobs=1
    )


def test_directional_reach_is_independent_of_source_orientation() -> None:
    canonical = _rows(1)[0]
    canonical.update(
        canonical_fighter_a_id=2,
        canonical_fighter_b_id=1,
        canonical_fighter_a_name="Zed",
        canonical_fighter_b_name="Ann",
        label_fighter_a_win=1,
        reach_diff_x_stance_open_flag=8.0,
        age_diff=4.0,
    )
    neutral = _neutralize_row(canonical, COLS)
    assert neutral["reach_diff_x_stance_open_flag"] == -8.0
    assert neutral["age_diff"] == -4.0
    assert neutral["label_model_fighter_a_win"] == 0
    reverse = mirror_row(neutral)
    assert reverse["reach_diff_x_stance_open_flag"] == 8.0
    assert mirror_row(reverse)["age_diff"] == neutral["age_diff"]


def test_missing_bio_is_not_a_zero_height_or_age() -> None:
    assert _diff(None, 180) is None
    assert _diff(30, None) is None
    assert _diff(180, 175) == 5
    assert (
        _reach_stance_interaction(
            {"reach_cm": None, "stance": "Southpaw"}, {"reach_cm": 175, "stance": "Orthodox"}
        )
        is None
    )


def test_all_same_date_fights_stay_together_and_duplicates_fail() -> None:
    rows = _rows()
    train, cal, test = split_rows_train_cal_test(rows, 0.6, 0.2)
    assert train[-1]["event_date"] < cal[0]["event_date"]
    assert cal[-1]["event_date"] < test[0]["event_date"]
    with pytest.raises(ValueError, match="Duplicate"):
        split_rows_train_cal_test([*rows, rows[-1]], 0.6, 0.2)
    with pytest.raises(ValueError, match="three distinct"):
        split_rows_train_cal_test(_rows(4), 0.6, 0.2)


def test_real_xgboost_bundle_roundtrip_symmetry_and_no_test_fitting(tmp_path: Path) -> None:
    rows = _rows()
    train, cal, test = split_rows_train_cal_test(rows, 0.6, 0.2)
    bundle = fit_bundle(train, cal, COLS, _options())
    report, predictions = evaluate(bundle, test)
    assert report["ensemble_calibrated"]["bouts"] == len(test)
    assert all(r["member_raw_std"] >= 0 for r in predictions)
    expected = bundle.predict(test)
    reversed_rows = [mirror_row(r) for r in test]
    reversed_predictions = bundle.predict(reversed_rows)
    for a, b in zip(expected, reversed_predictions, strict=True):
        assert a["p_ensemble_calibrated"] + b["p_ensemble_calibrated"] == pytest.approx(1)
        assert a["member_raw_std"] == pytest.approx(b["member_raw_std"])
    # Inference accepts rows without outcome labels at all.
    no_labels = [{k: v for k, v in r.items() if k != "label_model_fighter_a_win"} for r in test]
    assert bundle.predict(no_labels) == expected
    bundle.save(tmp_path)
    loaded = EnsembleBundle.load(tmp_path)
    assert loaded.predict(test) == expected
    # Changing test outcomes changes scores, never the fitted models or probabilities.
    flipped = [dict(r, label_model_fighter_a_win=1 - r["label_model_fighter_a_win"]) for r in test]
    _, changed = evaluate(loaded, flipped)
    assert [r["p_ensemble_calibrated"] for r in changed] == [
        r["p_ensemble_calibrated"] for r in expected
    ]
    with pytest.raises(ValueError, match="strictly after"):
        evaluate(loaded, train)
    with pytest.raises(ValueError, match="locked development"):
        evaluate(loaded, test, external=True)
    # A future external window is inference-only and leaves every bundle byte intact.
    future = [
        dict(r, bout_id=r["bout_id"] + 1000, event_date=date(2019, 1, 1) + timedelta(days=i))
        for i, r in enumerate(test)
    ]
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    external, _ = evaluate(loaded, future, external=True)
    assert external["evaluation_kind"] == "external_frozen"
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    (tmp_path / "imputer_0.joblib").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        EnsembleBundle.load(tmp_path)


def test_development_boundary_and_calibration_separation() -> None:
    rows = _rows()
    train, cal, _ = split_rows_train_cal_test(rows, 0.6, 0.2)
    with pytest.raises(ValueError, match="precede"):
        fit_bundle(cal, train, COLS, _options())
    with pytest.raises(ValueError, match="development boundary"):
        fit_bundle(train, [dict(r, event_date=date(2020, 1, 1)) for r in cal], COLS, _options())
    with pytest.raises(ValueError, match="distinct ensemble seeds"):
        EnsembleOptions(seeds=(42, 42)).validate()


def test_train_outputs_and_no_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "run"
    train_ensemble(_rows(), COLS, _options(), out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["train_date_max"] < manifest["calibration_date_min"]
    assert "disagreement_thresholds" in manifest
    assert (out / "calibration_predictions_bout_level.csv").exists()
    with pytest.raises(FileExistsError):
        train_ensemble(_rows(), COLS, _options(), out)


def test_walk_forward_expanding_chronology_and_pooled_counts(tmp_path: Path) -> None:
    rows = _rows(72)
    for i, row in enumerate(rows):
        row["event_date"] = date(2015 + i // 12, 1, 1) + timedelta(days=i % 12)
    options = EnsembleOptions(
        development_end=date(2020, 12, 31), seeds=(42, 73), n_estimators=4, n_jobs=1
    )
    report = walk_forward(rows, COLS, options, [2018, 2019, 2020], tmp_path / "folds")
    assert report["pooled"]["ensemble_calibrated"]["bouts"] == 36
    assert len(report["folds"]) == 3
    for year in (2018, 2019, 2020):
        manifest = json.loads((tmp_path / "folds" / str(year) / "manifest.json").read_text())
        assert manifest["fit_date_max"] < str(date(year, 1, 1))
        assert manifest["calibration_date_min"] >= str(date(year - 1, 1, 1))


def test_event_bootstrap_paired_identical_models_have_zero_delta() -> None:
    predictions = [
        {
            "event_date": date(2020, 1, 1) + timedelta(days=i // 2),
            "label_model_fighter_a_win": i % 2,
            "p_ensemble_calibrated": 0.7,
            "p_single_calibrated": 0.7,
        }
        for i in range(12)
    ]
    result = event_bootstrap_intervals(predictions, repeats=50)
    assert result["event_dates"] == 6
    delta = result["metrics"]["ensemble_minus_single_brier"]
    assert delta == {"estimate": 0.0, "low": 0.0, "high": 0.0}


def test_unmapped_statistics_fighter_never_falls_back_to_round_parity() -> None:
    from ukab.app.services.ufcstats_persist_fight import _fighter_id_for_row

    assert _fighter_id_for_row({"fighter_name": "Ann"}, {"Ann": 1}, [1, 2], 0) == 1
    with pytest.raises(RuntimeError, match="Could not map fighter"):
        _fighter_id_for_row({"fighter_name": "Unknown"}, {"Ann": 1}, [1, 2], 0)


def test_external_cli_runs_inference_without_any_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from xgboost import XGBClassifier

    from ukab.app.cli.phase4_research import main
    from ukab.app.services.phase4_dataset import FEATURE_SCHEMA_VERSION

    rows = _rows()
    train, cal, test = split_rows_train_cal_test(rows, 0.6, 0.2)
    bundle = fit_bundle(train, cal, COLS, _options())
    bundle_dir = tmp_path / "bundle"
    bundle.save(bundle_dir)
    future = [
        dict(r, bout_id=r["bout_id"] + 2000, event_date=date(2019, 1, 1) + timedelta(days=i))
        for i, r in enumerate(test)
    ]
    data_path = tmp_path / "future.json"
    data_path.write_text(
        json.dumps(
            {
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "feature_columns": COLS,
                "rows": future,
            },
            default=str,
        )
    )

    def reject_fit(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("External evaluation must not fit models.")

    monkeypatch.setattr(XGBClassifier, "fit", reject_fit)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "phase4_research",
            "evaluate",
            "--dataset-json",
            str(data_path),
            "--bundle",
            str(bundle_dir),
            "--start-date",
            "2019-01-01",
            "--end-date",
            "2019-12-31",
            "--output",
            str(tmp_path / "external"),
        ],
    )
    before = {p.name: p.read_bytes() for p in bundle_dir.iterdir()}
    assert main() == 0
    result = json.loads((tmp_path / "external" / "metrics.json").read_text())
    assert result["evaluation_kind"] == "external_frozen"
    assert result["ensemble_calibrated"]["bouts"] == len(test)
    assert before == {p.name: p.read_bytes() for p in bundle_dir.iterdir()}


def test_dataset_rejects_stale_dates_labels_and_incomplete_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy import select, update

    import ukab.app.services.phase4_dataset as dataset
    from ukab.app.models.bout import Bout
    from ukab.app.models.bout_training_feature import BoutTrainingFeature
    from ukab.tests.test_phase4_xgboost_calibrated import _seed_dataset, _setup_engine

    engine = _setup_engine()
    monkeypatch.setattr(dataset, "get_engine", lambda: engine)
    with engine.begin() as connection:
        _seed_dataset(connection, n=6)
        bouts = list(connection.execute(select(Bout).order_by(Bout.id)).mappings())
        connection.execute(
            update(Bout)
            .where(Bout.id == bouts[0]["id"])
            .values(winner_fighter_id=bouts[0]["fighter_b_id"])
        )
        connection.execute(
            update(BoutTrainingFeature)
            .where(BoutTrainingFeature.bout_id == bouts[1]["id"])
            .values(event_date=date(2010, 1, 1))
        )
        connection.execute(update(Bout).where(Bout.id == bouts[2]["id"]).values(round_ended=None))
    actual = dataset.load_dataset(date(2000, 1, 1), date(2026, 4, 25))
    assert len(actual.rows) == 3
