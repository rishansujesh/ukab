"""Frozen development runs, walk-forward studies, and inference-only evaluation."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

from ukab.app.services.phase4_dataset import (
    FEATURE_SCHEMA_VERSION,
    load_dataset,
    validate_rows,
)
from ukab.app.services.phase4_ensemble import (
    EnsembleBundle,
    EnsembleOptions,
    evaluate,
    train_ensemble,
    write_json,
    write_predictions,
)
from ukab.app.services.phase4_validation import event_bootstrap_intervals, walk_forward


def _data(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    if args.dataset_json:
        payload = json.loads(Path(args.dataset_json).read_text())
        if payload.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
            raise ValueError("Dataset needs the current neutral feature-schema version.")
        rows, columns = payload["rows"], payload["feature_columns"]
        for row in rows:
            row["event_date"] = date.fromisoformat(row["event_date"])
        rows = [r for r in rows if args.start_date <= r["event_date"] <= args.end_date]
    else:
        dataset = load_dataset(args.start_date, args.end_date)
        rows, columns = dataset.rows, dataset.feature_columns
    validate_rows(rows)
    return rows, columns


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "train", "walk-forward", "evaluate"))
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2013, 1, 1))
    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        required=True,
        help="Explicit locked end date; no implicit all-history training.",
    )
    parser.add_argument(
        "--development-end",
        type=date.fromisoformat,
        default=date(2026, 4, 25),
        help="Locked historical development limit, independent of test end date.",
    )
    parser.add_argument("--dataset-json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--test-years", type=int, nargs="+", default=[2021, 2022, 2023, 2024, 2025])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73, 101, 137, 211, 307, 401])
    parser.add_argument("--seed-only", action="store_true")
    parser.add_argument("--calibration-method", choices=("isotonic", "sigmoid"), default="isotonic")
    parser.add_argument("--n-estimators", type=int, default=300)
    args = parser.parse_args()
    if args.command == "evaluate" and args.bundle is None:
        parser.error("evaluate requires --bundle")
    if args.output.exists():
        raise FileExistsError("Use a new output path; existing runs will not be overwritten.")
    rows, columns = _data(args)
    if args.command == "export":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            args.output,
            {
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "feature_columns": columns,
                "rows": rows,
            },
        )
        print(f"EXPORTED bouts={len(rows)} file={args.output}")
        return 0
    options = EnsembleOptions(
        development_end=args.development_end,
        seeds=tuple(args.seeds),
        event_bootstrap=not args.seed_only,
        calibration_method=args.calibration_method,
        n_estimators=args.n_estimators,
    )
    if args.command == "train":
        report = train_ensemble(rows, columns, options, args.output)
    elif args.command == "walk-forward":
        report = walk_forward(rows, columns, options, args.test_years, args.output)
    else:
        bundle = EnsembleBundle.load(args.bundle)
        if columns != bundle.columns:
            raise ValueError("Evaluation feature schema/order differs from the frozen bundle.")
        # This path never calls fit, recalibrates, or changes the saved bundle.
        report, predictions = evaluate(bundle, rows, external=True)
        report["performance_intervals"] = event_bootstrap_intervals(predictions)
        args.output.mkdir(parents=True)
        write_json(args.output / "metrics.json", report)
        write_predictions(args.output / "predictions.csv", predictions)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "results": report.get("ensemble_calibrated", report.get("pooled")),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
