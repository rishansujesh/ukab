# Original heuristic features in the UKAB challenger

The three original striking, offensive grappling, and defensive grappling composites were restored as a separate feature group. The five original matchup interactions were tested separately and together with the composites. This closes the gap left when a separate challenger feature pipeline was created without the original formulas.

**Decision: keep the unchanged challenger as the primary probability model.** The composites-only model picked five more winners on the 304 newer fights, but it picked five fewer on the 571-fight historical feedback check. Its probability scores did not improve on either check. No variant met the predeclared threshold for a Kalshi blend retest.

## Matched feature comparison

The four variants used the same XGBoost settings, sigmoid calibration, training and calibration rows, and event-date history rules. The legacy features preserve the original percentage units, rounding, zero handling, and bout duration convention. On 18 sample matchups, all 144 restored inputs matched the database-backed Phase 3 computation after aligning the rule for unknown fighter biographies.

| Variant | Selection (1,258): correct / log loss | Confirmation, fixed histories (571) | Confirmation, rolling histories (571) | Strict newer sample (304) |
|---|---:|---:|---:|---:|
| Challenger, unchanged | 802 / 0.64433 | 366 / **0.64474** | **378 / 0.63474** | 182 / **0.67019** |
| Add original composites | **810** / 0.64460 | 366 / 0.64634 | 373 / 0.63552 | **187** / 0.67047 |
| Add original interactions | 802 / 0.64441 | 365 / 0.64733 | 374 / 0.63753 | 182 / 0.67289 |
| Add both | 803 / **0.64424** | 366 / 0.64787 | 376 / 0.63738 | 185 / 0.67048 |

Adding both just edged the baseline on the 2022–2024 selection folds. It then lost two correct picks and increased log loss by 0.00264 on the 2025–April 25, 2026 rolling confirmation. Adding only composites raised newer accuracy from 59.9% to 61.5%, while slightly worsening Brier (0.23589 → 0.23653) and log loss. The paired 95% event-date bootstrap interval for the newer-sample accuracy difference was approximately −0.3 to +3.4 percentage points. The newer window was reserved for evaluation and never used to choose the model.

## Older models

| Saved older model | Correct on the same 571 historical fights | Log loss |
|---|---:|---:|
| Original Phase 4C XGBoost, raw | 421 (73.7%) | 0.56582 |
| Original Phase 4C XGBoost, isotonic | 423 (74.1%) | 0.51331 |
| First frozen ensemble, raw | 365 (63.9%) | 0.64620 |
| First frozen ensemble, isotonic | 366 (64.1%) | 0.66549 |
| First frozen single XGBoost, isotonic | 357 (62.5%) | 0.69415 |

These are saved predictions on the same bouts under different training and feature recipes. The original model's rows come from its previously inspected historical holdout, and its split shared event dates at adjacent partition boundaries. Its fitted imputer was not saved, so an exact newer-fight replay of that artifact was unavailable. The first frozen ensemble and single model can be compared under the same strict newer-fight protocol. On those 304 fights, the old raw ensemble picked 169 (log loss 0.68355), the old raw single picked 168 (0.67891), the old calibrated ensemble picked 165 (0.77027), and the old calibrated single picked 170 (0.76271).

## Cutoff and replay

Selection used historical whole-event folds. The restored models fit and calibrated on the same bout IDs as the original challenger, all through April 25. Fighter histories and model weights stayed frozen for the newer sample. Predictions were saved and hashed before the scoring code read winner labels. No newer results fed training, calibration, feature updates, selection, or the Kalshi decision. Fighter bios retain the existing limitation that UFCStats does not version them historically.

- [Protocol](protocol.txt) and [freeze record](freeze.json)
- [Historical metrics, fold scores, and paired intervals](historical_metrics.json)
- [Historical per-fight probabilities](historical_predictions.csv)
- [Newer metrics](external_metrics.json) and [predictions sealed before labels](external_predictions.csv)

The restoration is implemented in [legacy_features.py](legacy_features.py) and [ablation.py](ablation.py). To replay, inflate the archived inputs with the repository archive verifier. Run the script with the pinned environment in a disposable copy without this experiment's generated outputs. Use the develop subcommand to select and freeze, then external with the existing PostgreSQL environment to score. The market subcommand checks the historical threshold and skips the blend comparison for this run.
