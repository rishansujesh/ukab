"""Recompute saved Phase 4C metrics without loading a model or changing data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ukab.app.services.phase4_ensemble import score, write_json
from ukab.app.services.phase4_validation import event_bootstrap_intervals


def audit(path: Path) -> dict[str, Any]:
    metrics = json.loads((path / "metrics.json").read_text())
    with (path / "test_predictions_bout_level.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len({r["bout_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate fights in bout-level prediction artifact.")
    y = np.array([int(r["label_model_fighter_a_win"]) for r in rows])
    raw = np.array([float(r["p_raw_model_fighter_a_win_symmetry_adjusted"]) for r in rows])
    p = np.array([float(r["p_calibrated_model_fighter_a_win_symmetry_adjusted"]) for r in rows])
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probabilities in saved artifact.")
    computed = score(y, p)
    saved = metrics["calibrated_test_metrics_bout_level"]
    matching = {
        key: bool(np.isclose(computed[key], saved[key], atol=1e-10))
        for key in ("accuracy", "log_loss", "brier_score", "roc_auc", "ece")
    }
    ranges = metrics["date_ranges"]
    bootstrap_rows = [
        dict(r, p_ensemble_calibrated=float(p[i]), p_single_calibrated=float(raw[i]))
        for i, r in enumerate(rows)
    ]
    intervals = event_bootstrap_intervals(bootstrap_rows)
    intervals["metrics"] = {
        key.replace("ensemble", "calibrated").replace("single", "raw"): value
        for key, value in intervals.get("metrics", {}).items()
    }
    return {
        "source": str(path),
        "bouts": len(rows),
        "computed_calibrated_metrics": computed,
        "saved_metrics_match": matching,
        "performance_intervals_calibrated_vs_raw": intervals,
        "same_date_train_calibration_boundary": ranges["train_date_max"]
        == ranges["calibration_date_min"],
        "same_date_calibration_test_boundary": ranges["calibration_date_max"]
        == ranges["test_date_min"],
        "imputer_saved": (path / "imputer.joblib").exists(),
        "development_test_end": ranges["test_date_max"],
        "exact_zero_or_one_probabilities": int(np.sum((p == 0) | (p == 1))),
        "interpretation": "Recomputed metrics validate artifact arithmetic, not historical feature "
        "availability, generalization, or data-source correctness. Bootstrap "
        "comparison here is calibrated versus raw, not ensemble versus single.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.model_dir)
    if args.output.exists():
        raise FileExistsError("Choose a new audit output path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(
        json.dumps(
            {
                "bouts": report["bouts"],
                "saved_metrics_match": report["saved_metrics_match"],
                "imputer_saved": report["imputer_saved"],
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
