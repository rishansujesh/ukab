# Model audit: Phase 4C and Phase 4D readiness

> Historical implementation record. The frozen backtest, follow-up experiments,
> and current results are in [UKAB research results](RESEARCH_RESULTS.md).

## Finding

The saved Phase 4C metrics are reproducible from their prediction CSV. The project
has a useful probability forecasting baseline. This audit does not establish that
the model generalizes to newer UFC fights or that every source record is correct.

No new UFC results have been ingested or used for fitting/evaluation in this task.
The original Downloads repository and all original serialized models are unchanged.

## Recomputed evidence from existing artifacts

1,094 distinct held-out fights across 110 event dates, September 9, 2023 through
April 25, 2026. Values below use one symmetry-adjusted probability per fight.

| Metric | Raw XGBoost | Isotonic calibrated |
|---|---:|---:|
| Log loss | 0.570149 | 0.524028 |
| Brier score | 0.192190 | 0.176936 |
| AUC | 0.809108 | 0.809807 |
| ECE | 0.103017 | 0.037320 |
| Accuracy | 0.724863 | 0.727605 |

The saved and recomputed accuracy, log loss, Brier, AUC, and ECE agree to numerical
precision. No duplicate bout IDs were found in this bout-level prediction file.

A 400-resample paired bootstrap over event dates gives descriptive 95% intervals:

- Calibrated Brier: 0.1670–0.1865.
- Calibrated log loss: 0.5006–0.5486.
- Calibrated-minus-raw Brier: -0.0195 to -0.0111.
- Calibrated-minus-raw log loss: -0.0581 to -0.0337.

Thus calibration's benefit is visible within this holdout. This resampling does
not account for repeated model selection on the same historical labels, every
repeated-fighter dependency, or systematic errors shared by all source records.

Brier and log loss measure the quality of probabilities *relative to the labels
and features supplied*. Good scores cannot, by themselves, rule out leakage or
source errors. They also combine discrimination and calibration, so inspect
reliability bins and subgroup scores as well as aggregate values.

## Confirmed code/artifact issues

| Issue | Consequence | Action in working copy |
|---|---|---|
| Reach/stance interaction does not flip when fighters reverse | Inconsistent fighter representation; effect on reported scores unknown | Fixed neutralization and mirroring, regression test added |
| Missing bio fields become numeric zero before taking differences | Artificial age/height/reach gaps rather than missing data | Preserve nulls; existing feature rows need rebuilding |
| Train/calibration and calibration/test share boundary dates | Same event can appear on both sides; event-level separation is absent | Group split boundaries by whole dates |
| Calibrated artifacts omit fitted median imputer | Original inference cannot be reproduced reliably from saved files alone | New Phase 4C runs save imputer; ensemble saves all preprocessing |
| Unrecognized stats fighter can fall back to row position/round parity | May attach stats to the wrong fighter, sometimes both to one fighter | Fail explicitly; historical records still need checking |
| Shared dataset loader trusts stored labels/date after canonical changes | Stale feature records can enter training | Require completed result, winner consistency, and matching event date |
| Baseline comparison contains stale hardcoded logistic numbers | Apparent comparisons are not matched experiments | Ensemble compares a newly fitted single model on the same partitions; old code flagged |

The old isotonic bout probabilities contain 33 exact zero/one values. Good holdout
log loss does not make these certainty claims reliable. New ensemble probabilities
use a documented fixed floor; sigmoid remains available for historical comparison.

## Checks that passed

- Historical fight-stat snapshots query strictly earlier event dates.
- Current profile aggregate performance fields are deliberately excluded from snapshots.
- Model features exclude database IDs, labels, and timestamps.
- Existing chronological partitions are created before fighter mirroring.
- Calibration is fitted separately from the test partition.
- The saved aggregate metrics use 1,094 actual fights, not 2,188 independent fights.
- Tests exercise actual small XGBoost models, serialization/reloading, symmetry,
  disjoint dates, fitted-data boundaries, and frozen external inference.

## Remaining empirical questions

- Full database identity/statistics quality, missingness, placeholder dates, and
  exact reasons for modeling exclusions need SQL/source verification.
- Some profile fields are current values rather than point-in-time revisions.
- Single-holdout results have already influenced development decisions. Repeating
  evaluation on that period does not create fresh out-of-sample evidence.
- Walk-forward validation must be run on the actual dataset before asserting stability.
- Ensemble disagreement must predict higher forecast error before it is useful as
  a risk filter. Shared model/data bias can leave all members confidently wrong.

## Execution status

Ruff, mypy, and pytest pass in the working copy. Full database training and
walk-forward evaluation could not run: the local PostgreSQL connection is denied
by this task's network sandbox. Therefore there are no measured Phase 4D full-data
results and no claims that the ensemble outperforms the existing model.

See `PHASE4D.md` for commands, artifacts, and the later frozen newer-fights protocol.
The machine-readable original-artifact audit is
`artifacts/audits/phase4c_original.json`.

References: scikit-learn probability calibration documentation
(https://scikit-learn.org/stable/modules/calibration.html) and XGBoost parameter
reference (https://xgboost.readthedocs.io/en/stable/parameter.html).
