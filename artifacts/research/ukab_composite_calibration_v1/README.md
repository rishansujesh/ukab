# Composite challenger calibration and market blends

A fixed 10% pull toward 50% improved both probability scores for the composites-only challenger on the 304 newer fights, with two fewer correct picks than the prior sigmoid result. The historical selection still favored the existing sigmoid. A 75% Kalshi and 25% composites blend added six correct picks across the original 277 matched fights. The later window had one extra correct pick and worse probability scores than Kalshi alone.

## Standalone model

| Forecast | Correct out of 304 | Accuracy | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Unchanged challenger with sigmoid | 182 | 59.9% | 0.23589 | 0.67019 |
| Composites with sigmoid, historical selection | 187 | 61.5% | 0.23653 | 0.67047 |
| Composites without calibration | 185 | 60.9% | 0.23256 | 0.65792 |
| Composites with regularized temperature | 185 | 60.9% | 0.23437 | 0.66348 |
| Composites with segmented logit scaling | 185 | 60.9% | 0.23413 | 0.66246 |
| Composites with smoothed isotonic | 185 | 60.9% | 0.23882 | 0.67516 |
| Composites with standard isotonic | 185 | 60.9% | 0.24092 | 0.68277 |
| Composites with 10% pull toward 50% | 185 | 60.9% | **0.23239** | **0.65727** |

Accuracy counts the winners picked. Brier score is the mean squared error of the winner probabilities. Log loss penalizes confident misses more heavily. Lower is better for both probability metrics. The fixed pull maps 80% to 77% and 20% to 23%. It preserves the raw probability order and winner picks. The extra two correct picks with the archived sigmoid arise at numerical 50% ties. AUC ranged from 0.655 to 0.657 across the table.

The cutoff was April 25, 2026. Historical selection pooled 1,258 bouts across 2022–2024 and picked the original sigmoid on both scores. The 571-bout 2025–April 25 confirmation ran under frozen-history and earlier-card feedback rules. With earlier-card feedback, temperature came close to sigmoid on both scores (0.63544 vs 0.63552 log loss and 0.22213 vs 0.22203 Brier). The fixed pull scored 0.63990 and 0.22417 on that split. Final learned calibrators used 201 existing calibration bouts through the cutoff. The 304 newer fights were scored with frozen history, and their outcomes were used only to calculate metrics. Those fights were part of earlier retrospective studies, so the comparison does not constitute a fresh prospective test.

On the newer fights, the calibrated composite's improvements from fixed shrinkage were 0.00414 in Brier and 0.01321 in log loss. Both event-level paired 95% intervals included zero. Applying the same fixed pull to the unchanged challenger's raw probabilities gave 182 correct, 0.23203 Brier and 0.65667 log loss. The composites had three more correct picks under that same treatment, with slightly worse probability scores and paired intervals spanning zero.

## Market comparisons

Market mixes used earlier-card feedback probabilities for fighters. The benchmark uses archived pre-card Kalshi quotes and separately archived sportsbook closing-price proxies. The Kalshi sample has 149 matched bouts in 2025 and 128 from January through April 25, 2026. Neither archive supplied quotes for the 304 newer fights in this experiment.

| Kalshi forecast | 2025 correct / 149 | Early 2026 correct / 128 | Pooled correct / 277 | Pooled Brier | Pooled log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kalshi alone | 96 | 88 | 184 | 0.21066 | 0.60842 |
| 75% Kalshi and 25% unchanged challenger | 100 | 89 | 189 | 0.20919 | 0.60585 |
| 75% Kalshi and 25% composites | 101 | 89 | **190** | 0.20924 | 0.60607 |
| 90% Kalshi and 10% composites | 97 | 89 | 186 | 0.20973 | 0.60659 |

August–December 2025 walk-forward selection covered fixed linear and log-odds blends at 10%, 25%, and 50% model weight, a learned log-odds weight, and a disagreement-gated residual. It considered raw market and a market-only slope adjustment as controls. The selected Kalshi method, a 50/50 log-odds blend, got 85/128 right in the later window (0.20674 Brier and 0.60003 log loss). Kalshi alone got 88/128 (0.20250 and 0.58786). The fixed 75/25 composites blend got 89/128 (0.20362 and 0.59200), with paired intervals spanning zero versus Kalshi alone. A fixed 90/10 log-odds blend came closest on that window, with 89/128 correct, 0.20255 Brier, and 0.58840 log loss.

The later sportsbook check yielded 96/134 correct and 0.57531 log loss for sportsbook alone, 97/134 and 0.58269 for the fixed 75/25 composites blend, and 96/134 and 0.57627 for the historically selected disagreement-gated blend. The exploratory cross-check combined each calibration variant with fixed 10% and 25% model weights. Raw market probabilities retained the best later-window scores in both archives among those linear mixes. The fixed 75/25 composite blend's simulated Kalshi replay returned $0.92 across five qualifying contracts at a five-point edge threshold after estimated fees. The small sample and wide interval leave any tradable edge unresolved.

The fixed 75/25 composite blend is a candidate for fresh timestamped testing. The old calibration remains the historical selection, and the pooled Kalshi accuracy benefit did not carry over to probability scores in the later window.

## Evidence and reproduction

- [Protocol](protocol.txt), [calibration freeze](freeze.json), [historical calibration metrics](historical_metrics.json), [newer-fight metrics and intervals](external_metrics.json), and [newer-fight predictions sealed before scoring](external_predictions.csv).
- [Market selection](market_lock.json), [market metrics and intervals](market_metrics.json), [later market predictions](market_later_predictions.csv), [exploratory mix sensitivity](exploratory_calibration_blend_sensitivity.json), and [same-calibration comparison with the unchanged challenger](unchanged_baseline_diagnostic.json).

From the repository root, use a disposable copy with the inflated research inputs and the preceding composite ablation in place. The development and market steps check for existing lock and results files. Move the generated files aside in the disposable copy before replay. The external step uses the original PostgreSQL metadata via the existing local `.env` and the archived outcome ledger.

```sh
run_dir=artifacts/research/ukab_composite_calibration_v1
uv run --frozen python "$run_dir/calibrate.py" develop
uv run --frozen python "$run_dir/mix.py" select
uv run --frozen python "$run_dir/mix.py" evaluate
uv run --frozen --env-file /path/to/existing/.env python "$run_dir/calibrate.py" external
uv run --frozen python "$run_dir/sensitivity.py"
```
