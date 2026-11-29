# Phase 4D: ensemble research and frozen evaluation

> Historical implementation record. The frozen backtest, follow-up experiments,
> and current results are in [UKAB research results](RESEARCH_RESULTS.md).

Implementation is complete in this working copy. Full-dataset training and
walk-forward research have NOT been run: this session cannot connect to the
local PostgreSQL server. No post-April-25 fights were ingested or evaluated.
Existing model directories are preserved.

## What is implemented

- Seven fixed-seed XGBoost members, with whole-event-date bootstrap resampling
  of training bouts by default. `--seed-only` disables bootstrap resampling.
- Chronological 60/20/20 development split, keeping every event date in a single
  partition. Original fights split before any fighter mirroring or resampling.
- A same-split, full-training-data seed-42 single-model comparator.
- Bout-level symmetry adjustment per member; calibration of the aggregate on
  a separate calibration period. Complementary calibration and inference enforce
  `p(A,B) = 1 - p(B,A)`.
- Isotonic default and sigmoid alternative. A fixed 1e-6 probability floor avoids
  asserting certainty from finite-sample calibration. It is not a tuned threshold.
- Raw member predictions, mean, sample standard deviation, min/max, and 10th/90th
  member quantiles. These describe model variation, not probability confidence bounds.
- Disagreement groups whose thresholds are learned from calibration predictions.
  Test labels never choose thresholds. Report Brier/log loss by group, correlation
  with squared error, and debut/low-sample subgroup performance.
- Per-year expanding walk-forward evaluation: all earlier years for training,
  the preceding calendar year for calibration, and the next year for testing.
- Paired event-date bootstrap intervals for performance and model differences.
  These are descriptive and do not capture every repeated-fighter dependency.
- Saved member models, fitted imputers, calibrators, exact feature order, seeds,
  versions, fitting dates/bout IDs, fitted-data hash, feature schema version,
  file checksums, and calibration disagreement thresholds.
- Loadable inference bundle. The external evaluation command never fits a model
  or calibrator and rejects dates/IDs belonging to fitted/development periods.
- Existing Phase 4C training now saves its fitted imputer too. This does not repair
  previously saved model directories automatically.

## Existing implementation fixes

1. Reverse `reach_diff_x_stance_open_flag` on both neutralization and mirroring.
2. Preserve missing values in matchup differences instead of treating missing age,
   height, or reach as zero. Rebuild feature rows from snapshots before exporting.
3. Keep same-date fights out of opposite partitions in all shared split functions.
4. Refuse to assign unrecognized fighter statistics by positional/round-parity guesses.
   This may surface ingestion failures that previously appeared to succeed.
5. Exclude stale feature rows whose date/outcome no longer matches the canonical bout.

## Run from the project folder after applying these changes

Keep the database and original model artifacts backed up as usual. These commands
write new experiment directories. Do not overwrite the Phase 4C originals.

```bash
uv run ruff check .
uv run mypy .
uv run pytest

# Recompute matchup differences from existing historical snapshots, without fetching
# new fights or modifying the raw/canonical UFC records. Check the failure count.
uv run python -m ukab.app.cli.build_training_features

# Export the development universe with the corrected orientation transformation.
uv run python -m ukab.app.cli.phase4_research export \
  --end-date 2026-04-25 \
  --output artifacts/datasets/development_v2.json

uv run python -m ukab.app.cli.phase4_research train \
  --dataset-json artifacts/datasets/development_v2.json \
  --end-date 2026-04-25 \
  --output artifacts/models/ensemble_v1

uv run python -m ukab.app.cli.phase4_research walk-forward \
  --dataset-json artifacts/datasets/development_v2.json \
  --end-date 2026-04-25 --test-years 2021 2022 2023 2024 2025 \
  --output artifacts/research/walk_forward_v1
```

Review ensemble versus single-model scores, per-year stability, and disagreement
subgroups before selecting a default. Do not keep tuning on the old holdout.
The primary comparator is refitted on exactly the same corrected split, not the
historical Phase 4B/4C numbers. The old baseline service contains hardcoded,
outdated logistic reference values: those are not a controlled comparison.

## Protocol for the later newer-fights evaluation

1. Preserve the original Phase 4C artifacts and original code. Recover its original
   fitted imputer from the exact historical training rows if an original-model
   comparison is required. Do not substitute an imputer fitted on newer fights.
2. Finish development using only records through **April 25, 2026**. The original
   base model was trained through February 13, 2021 and calibrated through
   September 9, 2023; its inspected test period runs through April 25, 2026.
   A fight excluded from training may still have been used for model selection.
3. Freeze the selected new bundle, settings, thresholds, and evaluation date range
   before looking at newer labels/scores. Record the bundle manifest/checksums.
4. Ingest the completed newer fights in a separate step, then build historical
   snapshots using strictly earlier dates. No training or calibration on those fights.
   Earlier fights within the newer test period may inform later fighter snapshots,
   as they would in chronological inference; model weights remain frozen.
5. Do not revise features/calibrators after looking at that test and still call the
   same period untouched. Report exclusion counts and data failures explicitly.
6. The saved manifest's development boundary remains April 25. Choose an explicit
   external end date that has already completed, then use inference-only evaluation:

```bash
uv run python -m ukab.app.cli.phase4_research evaluate \
  --bundle artifacts/models/ensemble_v1 \
  --start-date 2026-04-26 --end-date YYYY-MM-DD \
  --output artifacts/evaluations/newer_fights_v1
```

The `YYYY-MM-DD` above is a placeholder to fix before ingestion/scoring. This run
loads features from the database, uses the saved feature order and preprocessing,
and writes per-fight predictions, labels, metrics, reliability bins, subgroup
scores, and performance intervals. It never retrains or recalibrates.

## Limitations still requiring data checks

The database is PostgreSQL, not the old `artifacts/training_features.csv`, which has
only 65 rows. Do not train on that export as a substitute for the full database.
Current profile stance and potentially revised height/reach are not historically
versioned. Identity creation still uses exact names in places, so name collisions
and profile changes require an audit against source URLs. Earlier wrongly mapped
statistics are not repaired by making future ingestion fail closed. Known 1970
placeholder dates can enter prior-fight histories unless repaired or excluded.
The early/late striking ratio assumes five minutes per observed round, which
underestimates rates for partial rounds; this should be treated as a coarse feature.
None of these uncertainties can be resolved from saved aggregate scores alone.
