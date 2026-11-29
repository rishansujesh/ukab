# UKAB model improvement and frozen backtest

The selected model picked **182 of 304 winners (59.9%)** from May 2 through November 21, 2026. That is **13 more correct picks** than the prior raw ensemble when both used fighter histories frozen at April 25. It also improved Brier score, log loss, and AUC. The event-based uncertainty intervals still include zero against that reference on accuracy and both loss measures.

In the historical feedback simulation, **refreshing fighter records after each event helped**. Updating the probability calibration after each event or refitting the full model monthly gave no clear benefit over refreshing records alone. These simulations used only results from April 25, 2026 or earlier.

## What was locked before external scoring

- The 304 eligible fights were the same cohort as the previous backtest. The window was April 26 through November 21. The first scored fight was May 2. Coverage was 304/304 eligible fights across 28 events. Of 353 source bouts, 47 women’s division bouts and two bouts without a binary winner were excluded under the existing rules.
- The six selection folds were January–June and July–December of 2022, 2023, and 2024. Their 1,258 fights were scored with fighter histories frozen at the start of each test fold. Training and calibration both preceded each test fold and used separate event dates.
- Three additional folds checked temporal generalization after selection: January–June 2025 (219 bouts), July–December 2025 (217), and January–April 25, 2026 (135). The candidate was fixed for these checks. These were also the folds used to simulate outcome feedback.
- Selection used pooled **log loss** across 16 candidate configurations and three probability treatments. The final candidate fit on 5,267 fights through October 25, 2025 and calibrated on 201 fights from November 1, 2025 through April 25, 2026.
- The external run first read matchup metadata only. The model and opponent ratings used no external fight results or statistics, including those from earlier events in the window. Forecasts were saved and hashed before the code read winner labels. External bout IDs did not overlap fitting or calibration. All 10 freeze checksums matched after scoring.

The cutoff applies to fight history and fitting. Fighter bios come from stored profiles and lack historical versions, so some fields can reflect later source revisions. Fighters without a completed pre-cutoff fight got unknown bios in this study. Source matchup metadata includes participant identities, event date, division, and title status.

## Model and data changes tested

- **Fighter identity.** The pre-cutoff export uses the source-ID split for the confirmed Bruno Silva collision. Histories follow fighter IDs. The prior fitted models still reflect the original merge. This study did not rewrite ingestion or conduct an exhaustive identity audit.
- **Career stats and missing data.** Rates use observed fight time and leave unavailable evidence missing. XGBoost handles missing values directly. The logistic models use median filling and missingness indicators. Round-one and round-three pace account for partial rounds and recognized round lengths. Control time and division context are available. Scheduled rounds were excluded because legacy ingestion can derive that value from the number of rounds actually fought.
- **Opponent strength.** Global and division Elo are built in event order. Features include the ratings, historical opponent strength, win results adjusted for opponent strength, and how a fighter’s striking differed from what the opponent had previously landed or allowed. Both matchup orders are mirrored for fitting and combined at inference. Exact 50% picks use the predeclared alphabetical tie rule.
- **Sparse histories and recent form.** Tested shrinking rates toward division-level priors blended with a pooled prior, estimated from pre-2013 fights. Also tested giving recent fights more weight with a two-year half-life. Neither was included in the winning configuration.
- **Training window and complexity.** Compared expanding histories, a six-year trailing window, giving recent training fights more weight, six versus 12 months of calibration, shallower trees, and a five-model ensemble. The selected model used an expanding history and six months of calibration. The external gain combines a newer fit and revised features, so it cannot be attributed to a single change.

## Historical model selection

Each row shows the best probability treatment for that configuration by pooled historical log loss. The full results retain all 48 combinations and their fold metrics.

| Model or protocol | Correct | Accuracy | Brier ↓ | Log loss ↓ | AUC ↑ |
|---|---:|---:|---:|---:|---:|
| Elo alone (raw) | 704/1258 | 56.0% | 0.2456 | 0.6843 | 0.5768 |
| Logistic, career features (raw) | 770/1258 | 61.2% | 0.2321 | 0.6559 | 0.6508 |
| Logistic, all features (raw) | 781/1258 | 62.1% | 0.2271 | 0.6451 | 0.6724 |
| XGBoost, career features (sigmoid) | 768/1258 | 61.0% | 0.2299 | 0.6516 | 0.6626 |
| XGBoost, career plus opponent ratings (sigmoid) | 802/1258 | 63.8% | 0.2266 | 0.6443 | 0.6772 |
| XGBoost, career plus division shrinkage (sigmoid) | 785/1258 | 62.4% | 0.2301 | 0.6519 | 0.6636 |
| XGBoost, career plus recent form (sigmoid) | 775/1258 | 61.6% | 0.2303 | 0.6525 | 0.6605 |
| XGBoost, full minus ratings (sigmoid) | 779/1258 | 61.9% | 0.2302 | 0.6522 | 0.6610 |
| XGBoost, full minus division shrinkage (sigmoid) | 798/1258 | 63.4% | 0.2277 | 0.6466 | 0.6714 |
| XGBoost, full minus recent form (sigmoid) | 790/1258 | 62.8% | 0.2277 | 0.6467 | 0.6707 |
| XGBoost, all features (sigmoid) | 799/1258 | 63.5% | 0.2280 | 0.6473 | 0.6706 |
| XGBoost, trailing six training years (raw) | 784/1258 | 62.3% | 0.2287 | 0.6487 | 0.6667 |
| XGBoost, three-year training weight half-life (raw) | 790/1258 | 62.8% | 0.2280 | 0.6472 | 0.6686 |
| XGBoost, 12-month calibration (raw) | 784/1258 | 62.3% | 0.2291 | 0.6496 | 0.6640 |
| XGBoost, shallower trees (sigmoid) | 792/1258 | 63.0% | 0.2273 | 0.6457 | 0.6719 |
| Five XGBoost models, all features (sigmoid) | 796/1258 | 63.3% | 0.2277 | 0.6467 | 0.6716 |

Adding opponent ratings to career XGBoost reduced log loss from **0.6516 to 0.6443** and raised accuracy from **61.0% to 63.8%** on the same historical fights. The full-feature ensemble, shorter training window, recent weighting, and longer calibration did not win the search. The simpler configurations’ results show that adding every plausible feature together can be counterproductive.

Probability treatments for the selected model on the same six folds:

| Model or protocol | Correct | Accuracy | Brier ↓ | Log loss ↓ | AUC ↑ |
|---|---:|---:|---:|---:|---:|
| Raw | 803/1258 | 63.8% | 0.2272 | 0.6455 | 0.6760 |
| Sigmoid | 802/1258 | 63.8% | 0.2266 | 0.6443 | 0.6772 |
| Isotonic | 797/1258 | 63.4% | 0.2265 | 0.6941 | 0.6721 |

Sigmoid calibration gave a small log-loss improvement over raw probabilities. Isotonic had similar Brier but much worse log loss. Log loss penalizes very confident misses especially heavily. Brier measures average squared probability error. AUC measures how well probabilities rank winners above losers. Accuracy measures correct winner picks.

On the three later historical checks, the fixed candidate got **145/219**, **137/217**, and **84/135** right, for **366/571 (64.1%)** and **0.6447** log loss. Both selection and these checks preceded external scoring.

## Strict newer-fight results

| Model or protocol | Correct | Accuracy | Brier ↓ | Log loss ↓ | AUC ↑ |
|---|---:|---:|---:|---:|---:|
| **Selected challenger** | 182/304 | 59.9% | 0.2359 | 0.6702 | 0.6556 |
| Prior ensemble, raw, same strict history | 169/304 | 55.6% | 0.2450 | 0.6835 | 0.5950 |
| Prior ensemble, calibrated, same strict history | 165/304 | 54.3% | 0.2502 | 0.7703 | 0.5937 |
| Prior single model, raw, same strict history | 168/304 | 55.3% | 0.2430 | 0.6789 | 0.6012 |
| Prior single model, calibrated, same strict history | 170/304 | 55.9% | 0.2475 | 0.7627 | 0.5980 |
| Elo alone, same strict history | 161/304 | 53.0% | 0.2485 | 0.6902 | 0.5518 |
| Constant 50%, alphabetical tie rule | 148/304 | 48.7% | 0.2500 | 0.6931 | 0.5000 |

The previous backtest let outcomes from earlier cards in the external window update fighter histories, with model weights held fixed. Its best winner count was **176/304 (57.9%)** for the calibrated single model, six fewer picks than the new strict challenger. Its raw ensemble got **173/304**, Brier **0.2427**, and log loss **0.6785**. The strict rerun of the prior bundle is the direct comparison because it uses the same fighter history cutoff.

Against the strict prior raw ensemble, the challenger gained **4.28 percentage points** of accuracy and reduced Brier by **0.0091** and log loss by **0.0134**. A paired bootstrap across 28 event dates gave 95% intervals of **-0.7 to +9.0 percentage points** for accuracy, **-0.0198 to +0.0026** for Brier, and **-0.0396 to +0.0170** for log loss. The aggregate scores from this cohort were already known before this study. A future unseen window would give stronger confirmation. The original 72.8% historical result remains higher than the external results here.

The constant 50% benchmark is for probability scoring. Its observed accuracy reflects the alphabetical tie rule. Independent random winner picks have an expected accuracy of 50%.

## Confidence and abstaining

Every forecast has a win probability for each fighter and a confidence score equal to the probability assigned to the predicted winner. The selected model is a single model, so there is no ensemble disagreement to report.

| Minimum forecast confidence | Picks kept and coverage | Correct | Accuracy on kept picks | Average forecast confidence |
|---|---:|---:|---:|---:|
| At least 55% | 245/304 (80.6%) | 156 | 63.7% | 70.0% |
| At least 60% | 203/304 (66.8%) | 132 | 65.0% | 72.6% |
| At least 65% | 147/304 (48.4%) | 103 | 70.1% | 76.4% |
| At least 70% | 108/304 (35.5%) | 79 | 73.1% | 79.5% |

Close calls below 55% confidence went **26/59 (44.1%)**. The group at 70% or higher went **79/108 (73.1%)** versus **79.5%** average forecast confidence. Confidence helps rank picks, but some probabilities still overstate certainty. These thresholds were specified before scoring. The headline 59.9% includes every eligible fight.

## Event feedback on historical fights

Each historical card was forecast before any result from its event date entered the next state. The rolling versions used settled results and stats to update history and Elo for later dates. All simulations ended by April 25.

| Model or protocol | Correct | Accuracy | Brier ↓ | Log loss ↓ | AUC ↑ |
|---|---:|---:|---:|---:|---:|
| Frozen fighter histories | 366/571 | 64.1% | 0.2263 | 0.6447 | 0.6780 |
| Refresh fighter histories after each event date | 378/571 | 66.2% | 0.2217 | 0.6347 | 0.6951 |
| Refresh histories and update calibration after each event date | 378/571 | 66.2% | 0.2218 | 0.6349 | 0.6950 |
| Elo alone, frozen histories | 317/571 | 55.5% | 0.2472 | 0.6876 | 0.5652 |
| Refresh histories and refit monthly | 377/571 | 66.0% | 0.2228 | 0.6375 | 0.6920 |

Refreshing fighter history alone added **12 correct picks** and lowered log loss from **0.6447 to 0.6347**. Its paired 95% accuracy interval was about **+0.5 to +3.9 percentage points**. Updating a single positive calibration slope after every card left winner picks unchanged and slightly worsened log loss. The monthly simulation refit the full model and calibrator at each month boundary using only earlier dates. It did not outperform the simpler approach.

A live workflow can save forecasts before the card, join them to official results afterwards, track accuracy and probability scores, and update fighter histories for the next event. Logging that separately allows comparison against a frozen model and avoids changing the historical record of what the model actually predicted.

## Files and reproduction

- [Study protocol](protocol.txt), [frozen manifest](freeze_manifest.json), and [independent verification](verification.json)
- [Historical metrics](development_metrics.json), [selection predictions](historical_selection_predictions.csv), [feedback predictions](historical_check_predictions.csv), and [monthly refresh](historical_monthly_refresh.json)
- [External metrics](external_metrics.json), [forecasts saved before labels](external_predictions_before_labels.csv), and [separate outcomes](external_outcomes.csv)
- [Forecast CLI](forecast.py) accepts a JSON array of matchups and returns both win probabilities, a winner pick, and confidence. It uses the frozen April 25 history archive. It is a research tool, with live ingestion and deployment outside this study.

The study used UKAB f699b13 with Python 3.12, scikit-learn 1.8.0, and XGBoost 3.2.0. Run the scripts with that pinned checkout on PYTHONPATH and its environment active. Prepare.py exports history through the cutoff from PostgreSQL. Study.py runs the historical search and freezes the selected artifact. Simulate_refresh.py runs the historical monthly comparison. Score_external.py checks the freeze and guards against overwriting the scored result. Verify_artifacts.py recomputes metrics from saved files. Six tests cover cutoff isolation, event ordering, neutral ties, feedback timing, and confidence. The original checkout changes and previous backtest files were preserved.
