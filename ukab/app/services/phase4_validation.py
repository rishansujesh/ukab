"""Expanding-window evaluation confined to the development period."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ukab.app.services.phase4_dataset import validate_rows
from ukab.app.services.phase4_ensemble import (
    EnsembleOptions,
    evaluate,
    fit_bundle,
    score,
    write_json,
    write_predictions,
)


def walk_forward(
    rows: list[dict[str, Any]],
    columns: list[str],
    options: EnsembleOptions,
    test_years: list[int],
    out: Path,
) -> dict[str, Any]:
    validate_rows(rows)
    if not test_years or sorted(set(test_years)) != test_years:
        raise ValueError("Test years must be distinct and ascending.")
    if rows[-1]["event_date"] > options.development_end:
        raise ValueError("Walk-forward input exceeds the development period.")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new walk-forward output directory.")
    plans = []
    for year in test_years:
        cal_start, test_start = date(year - 1, 1, 1), date(year, 1, 1)
        test_end = min(date(year, 12, 31), options.development_end)
        train = [r for r in rows if r["event_date"] < cal_start]
        cal = [r for r in rows if cal_start <= r["event_date"] < test_start]
        test = [r for r in rows if test_start <= r["event_date"] <= test_end]
        if not train or not cal or not test:
            raise ValueError(f"Insufficient chronological data for fold {year}.")
        plans.append((year, train, cal, test, test_end))
    reports, all_predictions = [], []
    for year, train, cal, test, test_end in plans:
        bundle = fit_bundle(train, cal, columns, replace(options, development_end=test_end))
        cal_preds = bundle.predict(cal)
        bundle.manifest["disagreement_thresholds"] = np.quantile(
            [r["member_raw_std"] for r in cal_preds], [1 / 3, 2 / 3]
        ).tolist()
        report, predictions = evaluate(bundle, test)
        report.update(test_year=year, training_bouts=len(train), calibration_bouts=len(cal))
        fold_out = out / str(year)
        bundle.save(fold_out)
        write_json(fold_out / "metrics.json", report)
        write_predictions(fold_out / "predictions.csv", predictions)
        reports.append(report)
        all_predictions.extend(predictions)
    y = np.array([r["label_model_fighter_a_win"] for r in all_predictions], dtype=int)
    pooled = {
        name: score(y, np.array([r[key] for r in all_predictions]))
        for name, key in (
            ("ensemble_calibrated", "p_ensemble_calibrated"),
            ("single_calibrated", "p_single_calibrated"),
        )
    }
    result = {
        "folds": reports,
        "pooled": pooled,
        "policy": "Development evaluation only. Earlier fold outcomes may enter later "
        "training windows, as in scheduled retraining. No external fights used.",
    }
    write_json(out / "metrics.json", result)
    write_predictions(out / "predictions.csv", all_predictions)
    return result


def event_bootstrap_intervals(
    predictions: list[dict[str, Any]], repeats: int = 400
) -> dict[str, Any]:
    """Paired uncertainty in performance estimates, resampling whole event dates."""
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(predictions):
        groups.setdefault(str(row["event_date"]), []).append(i)
    if len(groups) < 2:
        return {"event_dates": len(groups), "reason": "Need at least two event dates."}
    y = np.array([r["label_model_fighter_a_win"] for r in predictions], dtype=int)
    p = np.array([r["p_ensemble_calibrated"] for r in predictions])
    s = np.array([r["p_single_calibrated"] for r in predictions])
    eps = np.finfo(float).eps

    def loss(q: np.ndarray) -> np.ndarray:
        q = np.clip(q, eps, 1 - eps)
        return np.asarray(-(y * np.log(q) + (1 - y) * np.log1p(-q)), dtype=float)

    measures = {
        "ensemble_brier": (p - y) ** 2,
        "ensemble_log_loss": loss(p),
        "ensemble_accuracy": ((p >= 0.5) == y).astype(float),
        "ensemble_minus_single_brier": (p - y) ** 2 - (s - y) ** 2,
        "ensemble_minus_single_log_loss": loss(p) - loss(s),
    }
    rng = np.random.default_rng(812)
    indices = list(groups.values())
    samples: dict[str, list[float]] = {key: [] for key in measures}
    for _ in range(repeats):
        selected = np.concatenate(
            [indices[int(i)] for i in rng.integers(0, len(indices), size=len(indices))]
        )
        for key, values in measures.items():
            samples[key].append(float(np.mean(values[selected])))
    return {
        "method": "paired event-date bootstrap, descriptive 95% percentile intervals",
        "repeats": repeats,
        "seed": 812,
        "event_dates": len(groups),
        "metrics": {
            key: {
                "estimate": float(np.mean(measures[key])),
                "low": float(np.quantile(values, 0.025)),
                "high": float(np.quantile(values, 0.975)),
            }
            for key, values in samples.items()
        },
        "limitation": "Event clustering does not capture all repeated-fighter dependence "
        "or uncertainty from selecting models on historical test results.",
    }
