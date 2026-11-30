# UKAB research results

## What the market comparison showed

On 269 newer fights with matched Kalshi quotes, the **75% Kalshi / 25% original UKAB** probability blend was the best balance of correct picks and probability scores among the blends. It picked **190/269** versus **188/269** for Kalshi alone, with log loss **0.60650** versus **0.60624**. The **50/50 log-odds blend** with tuned standalone UKAB picked **191/269**, the most on that sample, with Brier **0.21207** and log loss **0.61453** versus **0.20837** and **0.60650** for 75/25. The blends disagreed on 15 fights, with eight for 50/50 and seven for 75/25. See the [full newer comparison](../artifacts/research/ukab_autoresearch_v1/README.md#kalshi-on-a-shared-set-of-fights).

### Separate historical archive

A fixed **75% Kalshi / 25% UKAB** probability blend improved winner picks from **184/277 (66.4%) to 189/277 (68.2%)** on retrospective matched quotes. Log loss also improved in aggregate, from **0.6084 to 0.6058**. This is the clearest reason to investigate UKAB as a small adjustment to market odds. The paired interval for the log-loss improvement included zero.

| Kalshi dates | Fights | Market picks right | 75/25 picks right | Market log loss | 75/25 log loss |
|---|---:|---:|---:|---:|---:|
| May–December 2025 | 149 | 96 | 100 | 0.6261 | 0.6181 |
| January–April 25, 2026 | 128 | 88 | 89 | 0.5879 | 0.5915 |
| Full matched sample | 277 | 184 | 189 | 0.6084 | 0.6058 |

Four of the five added winners came in 2025. The blend added one correct pick in 2026, but its probability quality fell. Accuracy counts the most likely pick. Log loss also accounts for how much confidence the forecast placed in the winner.

## Model and evaluation record

1. **Original calibrated XGBoost.** The saved chronological holdout included 1,094 fights, with 72.8% accuracy and Brier 0.177 / log loss 0.524 after isotonic calibration. The original split divided two event dates across adjacent partitions. On the 1,090 overlapping historical bouts, original accuracy was 72.8% and corrected ensemble accuracy was 63.5%; changes to model construction, features, and splitting prevent attributing that gap to any one issue. See the [original audit](MODEL_AUDIT.md).
2. **Frozen ensemble.** The f699b13 bundle was selected and fitted before newer UFCStats results were ingested. Development data ended April 25, 2026; tree training and calibration ended in February 2021 and September 2023, respectively. It covered all 304 eligible bouts from 353 completed across 28 events. Existing eligibility rules excluded 47 women's division bouts and two outcomes without a single winner. The calibrated single model got 176/304 (57.9%), and the raw and calibrated seven-member ensembles each got 173/304 (56.9%). The raw ensemble had the best log loss of the three (0.6785). Earlier known results within the test window could update later fighter records without changing fitted weights. A source-ID split repaired the two Bruno Silva identities before evaluation features were rebuilt. The frozen fit preserves the original historical merge. See [coverage](../artifacts/backtests/frozen_20260425_20261121/coverage.json), [identity repair](../artifacts/backtests/frozen_20260425_20261121/fighter_identity_repair.json) and [metrics](../artifacts/backtests/frozen_20260425_20261121/evaluation/metrics.json).
3. **Pre-cutoff challenger.** Tested 16 configurations and three probability treatments. Selection used six whole-date historical folds in 2022–2024, followed by checks on 571 later historical fights ending April 25, 2026. Career XGBoost with opponent ratings and sigmoid calibration won selection by log loss. Additional experiments covered missing evidence, measured round durations, division shrinkage, recent form, training recency, and ensemble size. The strict external run froze both model and fighter histories at April 25. The challenger got **182/304 (59.9%)**, Brier 0.2359 and log loss 0.6702, versus **169/304 (55.6%)** for the old raw ensemble run under the same strict input rule. The paired uncertainty intervals included zero. Forecasts were written before winner labels were read. See the [full challenger report](../artifacts/research/ukab_pre_cutoff_study_v1/REPORT.md).
4. **Historical feedback and confidence.** On the 571 historical fights, refreshing settled card results and statistics before later cards improved accuracy from **366/571 (64.1%) to 378/571 (66.2%)**. Updating the calibration slope after every card or refitting monthly did not improve on refreshing fighter records alone. All forecasts for a card were issued before using any result from its date. This feedback simulation did not train on the separate 304-fight external sample. In the strict external challenger run, picks at 70% confidence or above went **79/108 (73.1%)** versus 79.5% average forecast confidence, and picks below 55% went 26/59. The optional [historical explorer fragment](../artifacts/research/ukab_pre_cutoff_study_v1/feedback_explorer.fragment.html) preserves the interactive card examples and needs a compatible visualization host.
5. **Market benchmark.** Used the saved feedback forecasts, with matched ESPN event schedules and Kalshi pre-card bid/ask candles, plus a separate Best Fight Odds sportsbook closing-price proxy. On 277 matched Kalshi fights, UKAB alone picked 181 versus the market's 184, with log loss 0.6377 versus 0.6084. On 557 sportsbook matches, UKAB picked 370 versus 378, with log loss 0.6319 versus 0.5943. On the 69 Kalshi disagreements UKAB was right 33 times and the market 36 times. Estimated one-contract returns from buying every model pick were +1.3%, turning negative with one cent more per entry. The 10-point value filter returned +11.4%, with a wide −13.6% to +39.6% interval and worse results in 2026. These are simulations at archived asks and estimated fees. Actual fills and any edge remain unverified. See the [benchmark summary](../artifacts/research/ukab_market_benchmark_v1/benchmark_summary.txt) and [per-bout odds and predictions](../artifacts/research/ukab_market_benchmark_v1/fight_by_fight_market_comparison.csv).
6. **Market blend experiments.** Compared 10%, 25%, and 50% probability and log-odds blends, confidence-dependent weights, fitted weights, market-only recalibration, residual models with a disagreement gate, and direct Elo and opponent-adjusted stat overlays. Selected using earlier 2025 dates and evaluated on January–April 25, 2026. The selected Kalshi hybrid gave 50% weight to UKAB in log-odds space and scored 0.5992 vs the raw market's 0.5879 (87 vs 88 correct), with −18.0% simulated return on 40 entries. The sportsbook disagreement model scored 0.5772 vs 0.5753 (94 vs 96 correct). A 10% log-odds blend happened to nearly match the market on the later Kalshi sample (0.5883, 89 correct). This was observed after evaluating alternatives and is an exploratory lead. See the [comparison of all variants](../artifacts/research/ukab_market_blend_study_v1/findings.txt) and [locked selection](../artifacts/research/ukab_market_blend_study_v1/selection_lock.json).

## Original heuristic feature retest

The original Phase 3 pipeline and frozen ensemble retained the three heuristic composites. The newer challenger omitted them when its separate feature builder was created. A controlled 2×2 study restored the three composite differences and five matchup interactions as separate groups. The unchanged challenger still led the historical rolling confirmation (378/571; log loss 0.63474). Composites alone picked five more winners under the strict newer-fight freeze (187/304 vs 182/304), but slightly worsened probability scores. No variant passed the historical gate for a Kalshi blend retest. See the [feature ablation report](../artifacts/research/ukab_composite_ablation_v1/README.md).

The follow-up calibration and market study compared seven probability transforms and retested blends on the archived odds. Pulling the composite model's raw probabilities 10% toward 50% gave the best newer-fight Brier and log loss (0.23239 and 0.65727, 185/304 correct). The historical selection still favored the original sigmoid. The 75% Kalshi and 25% composites blend picked 190/277 winners, up from 184 for Kalshi alone and 189 for the previous blend. On the later 128 matched fights it picked 89 versus Kalshi's 88, and Kalshi alone had better Brier and log loss. See the [calibration and market blend report](../artifacts/research/ukab_composite_calibration_v1/README.md).

## Autoresearch for tree tuning and odds inputs

The follow-up evaluated 564 configurations with a shared chronological scorer. On the same 304 newer fights, the tuned standalone/composites average picked 189 winners versus 182 for the archived sigmoid and lowered Brier and log loss. The archived raw model still had lower probability losses. The tuned composites model alone picked 192 with worse probability scores. The pooled market-offset tree improved both probability scores and tied Kalshi on early 2026 picks. On the 269 odds-matched newer fights it picked one more winner, and Kalshi had better Brier and log loss. See the [autoresearch report and frozen evidence](../artifacts/research/ukab_autoresearch_v1/README.md).

## Next experiment

Keep raw market odds as the control and shadow-score a fixed low-weight UKAB blend on future cards. Define the quote timestamp, probability weight, pass criteria, and cost assumptions before outcomes. Save timestamped forecasts for both before each card. Add settled fight results to fighter histories after the card, separately from model fitting. Compare paired log loss and Brier first, then winner picks and a cost-aware execution replay. Historical fighter profiles are not versioned, archived quotes can be thin, and aggregate results on the existing cohorts were already inspected. This archive does not establish live profitability or include a live market scoring or order execution system.

## Verify and reproduce

From the repository root:

```sh
python3 scripts/verify_research_archive.py
uv sync --frozen --python 3.12
uv run pytest -q
python3 scripts/verify_research_archive.py --inflate
```

The verifier checks the earlier studies' recorded freeze and selection digests and basic evidence row counts. The [autoresearch audit](../artifacts/research/ukab_autoresearch_v1/README.md#reproduce-the-archived-audit) independently checks the newer round's sealed forecasts, quote timing, and metrics. Inflation restores byte-exact local files from the gzip snapshots. Load only trusted pickle and joblib files.

To recalculate the published metrics from saved predictions, activate the root environment and include the repository root on the Python path:

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD"
(cd artifacts/research/ukab_pre_cutoff_study_v1 && python -m unittest -v test_study && python verify_artifacts.py)
(cd artifacts/research/ukab_market_benchmark_v1 && python evaluate_market.py)
```

The original study scripts and input snapshots are preserved. To rerun model selection or the market-blend evaluation, use an isolated copy of the corresponding study directory and its sibling inputs. For example, after inflating the inputs, in a disposable checkout move the previously scored `evaluation.json` out of the blend directory and run `python study.py evaluate` from that directory. Its relocated lock paths verify the original inputs and coefficients. These are reproducibility checks, not fresh evaluations on unseen fights. Rebuilding source data requires the original PostgreSQL data and/or network access to UFCStats, Kalshi, ESPN and Best Fight Odds. The database backup and unprocessed HTML/candle caches stay local. Paired odds, timestamps, outcome ledgers, model inputs, selected bundles and predictions are archived here.
