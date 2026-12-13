# UKAB autoresearch results

The search evaluated **564 XGBoost configurations across 11 series** and repeated the six highest-ranked configs in each series at two additional random seeds. It tested independent tuning for fighter-only XGBoost, direct odds inputs, and market-offset trees, plus small learned and fixed blends. Three workspace-scoped Codex CLI sessions contributed the quote collector, the low-dimensional market corrections, and the standalone search. One shared chronology and scorer controlled comparisons.

## Standalone model on the same 304 newer fights

| Model | Correct | Accuracy | Brier ↓ | Log loss ↓ | AUC ↑ |
|---|---:|---:|---:|---:|---:|
| Archived standalone with sigmoid | 182 | 59.9% | 0.23589 | 0.67019 | 0.65556 |
| Archived standalone raw | 182 | 59.9% | **0.23205** | **0.65705** | 0.65556 |
| Archived composites with sigmoid | 187 | 61.5% | 0.23653 | 0.67047 | 0.65660 |
| Archived composites with 10% pull toward 50% | 185 | 60.9% | 0.23239 | 0.65727 | 0.65603 |
| Tuned standalone | 184 | 60.5% | 0.23347 | 0.66263 | **0.65859** |
| Tuned standalone, three-seed average | 186 | 61.2% | 0.23345 | 0.66238 | 0.65764 |
| 50/50 average of tuned standalone and tuned composites | 189 | 62.2% | 0.23541 | 0.66693 | 0.65621 |
| Tuned composites | **192** | **63.2%** | 0.23872 | 0.67571 | 0.65252 |

The 50/50 two-family average picked seven more winners than the archived sigmoid challenger and improved both probability scores. The paired event-date 95% intervals included zero for all three differences. The uncalibrated archived standalone and fixed shrinkage had better probability scores than this average on these fights. The tuned composites model picked ten more winners than the archived sigmoid baseline with worse probability scores.

On the 571-fight historical confirmation with earlier-card feedback, the archived sigmoid challenger picked **378/571**, Brier **0.22170** and log loss **0.63474**. The two-family average picked **375/571**, Brier **0.22079** and log loss **0.63271**. The tuned composites picked 377 with Brier 0.22157 and log loss 0.63444. The tuned interactions model picked 381 with Brier 0.22218 and log loss 0.63520. No standalone candidate satisfied the historical requirement of lower Brier and log loss with at least as many correct picks.

| Locked standalone configuration | Depth | Trees | Learning rate | Minimum child weight | Row / column sampling | L2 | Probability treatment |
|---|---:|---:|---:|---:|---|---:|---|
| Archived base | 3 | 300 | 0.030 | 5 | 85% / 85% | 4 | Sigmoid |
| Tuned base | 2 | 1,400 | 0.010 | 6 | 80% / 100% | 1 | Regularized temperature |
| Tuned composites | 3 | 660 | 0.008 | 6 | 80% / 60% | 1 | Sigmoid |
| Tuned composites and interactions | 1 | 1,200 | 0.010 | 4 | 80% / 60% | 1.5 | Sigmoid |

The tuned base additionally used an eight-year tree-training window and split-loss penalty 0.1. The tuned composite-plus-interactions model used split-loss penalty 0.1. All four locked standalone configurations used their specified tree count.

## Kalshi on a shared set of fights

The early window used the previous 128 Kalshi matches through April 25, 2026. The newer window matched **269/304 (88.5%)**. Of the 35 unmatched fights, 30 lacked a winner-market match, two had ambiguous matches, and three lacked an ESPN schedule match. Quotes used the final valid synchronized bid/ask candle in the 30 minutes ending two hours before the earliest ESPN card start. Both fighters had valid two-sided quotes. The two documentation routes express dollars in different field names, and both were checked against actual responses. [Historical candles](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks) · [Current candles](https://docs.kalshi.com/api-reference/market/get-market-candlesticks)

| Forecast | Early correct / 128 | Early Brier ↓ | Early log loss ↓ | Newer correct / 269 | Newer Brier ↓ | Newer log loss ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Raw Kalshi | 88 | 0.20250 | 0.58786 | 188 | **0.20801** | 0.60624 |
| 75% Kalshi / 25% archived UKAB | 89 | 0.20354 | 0.59154 | 190 | 0.20837 | 0.60650 |
| 75% Kalshi / 25% archived composites | 89 | 0.20362 | 0.59200 | 189 | 0.20848 | 0.60635 |
| Direct odds inputs, original tree settings and sigmoid | 74 | 0.23883 | 0.67068 | 178 | 0.22286 | 0.63804 |
| Direct odds inputs, tuned and partially anchored to Kalshi | 85 | 0.21568 | 0.62060 | 187 | 0.21046 | 0.61070 |
| Direct odds inputs, tuned with pooled quote training | **90** | 0.20270 | 0.59085 | 186 | 0.20882 | 0.60705 |
| Market-offset trees, tuned on Kalshi only | 85 | 0.20833 | 0.60161 | 187 | 0.20916 | 0.60837 |
| Market-offset trees, tuned with pooled quote training | 88 | **0.19951** | **0.58062** | 189 | 0.20927 | 0.60862 |
| Market-only calibration curve | 88 | 0.20250 | 0.58794 | 188 | 0.20802 | **0.60619** |
| Blend selected in 2025, 50/50 in log-odds | 86 | 0.20718 | 0.60060 | **191** | 0.21207 | 0.61453 |

The **original 75/25 probability blend** is the reference for balancing accuracy and probability quality. It picked two extra winners against raw Kalshi on the newer sample with log loss 0.00025 higher. The **50/50 log-odds blend** with tuned standalone UKAB picked the most winners. It changed 15 picks relative to the original 75/25, winning eight of those disagreements while 75/25 won seven. The trade-off for that one net pick was a 0.00369 increase in Brier and a 0.00804 increase in log loss. On the earlier 128 fights, 75/25 picked 89 winners and 50/50 picked 86.

The historical six-pick gain was the 75/25 blend with **original UKAB composites** on the separate 277-fight archive (190 vs. 184 for raw Kalshi). The seven-pick gain came from averaging the two tuned **fighter-only** forecasts across the full 304 newer fights (189 vs. 182 for archived sigmoid UKAB).

Direct odds inputs helped compared with a fighter-only model trained on the same limited matched sample. On the newer 269, matched fighter-only with stock settings and sigmoid scored 166 correct and 0.65855 log loss. Adding odds at the same settings gave 178 and 0.63804. Tuning the odds trees at the same sigmoid treatment gave 179 and 0.62936. Pulling those tuned odds predictions halfway back toward market log-odds gave 187 and 0.61070. These fixed-model diagnostics clarify the incremental differences and did not change the selection.

Both pooled market models used the challenger augmented with all three original UKAB composite differences for striking, offensive grappling, and defensive grappling. The separate handcrafted matchup interactions were omitted. The pooled odds-input model received the market log-odds as a feature. The pooled offset model received the market log-odds as its starting prediction.

The pooled offset started with the market log-odds and fitted shallow trees to correct it using UKAB's fighter inputs. Its selected configuration was depth 1, 143 trees, learning rate 0.022, minimum child weight 18, row/feature sampling 100%/75%, L2 1, and L1 0.8. Training used Kalshi where available and a sportsbook closing-price proxy elsewhere, with one record per fight. Calibration, selection evaluation and confirmation used Kalshi rows only. The frozen correction was shrunk halfway toward raw Kalshi in log-odds space. It reduced early log loss by 0.00724 (paired 95% interval −0.01249 to −0.00043) and Brier by 0.00299, with the same picks total. On the larger newer sample its log loss increased by 0.00237, its Brier worsened, and it added one pick. The later paired difference intervals included zero. Across both periods descriptively, it picked 277/397 versus 276/397 and scored 0.59959 versus 0.60032 log loss. The two periods used different fitting origins and fighter-history rules, and the larger later window did not confirm the probability improvement.

The 75/25 archived UKAB blend picked two more winners than Kalshi on the newer comparison, with a 0.00025 increase in log loss. The 50/50 log-odds option picked three more with a larger probability penalty. On the separate early sportsbook check, a market-only curve picked 96/134 and scored 0.57393 log loss versus 96/134 and 0.57531 for the raw proxy. The tuned sportsbook odds-input model scored 95/134 and 0.58495. No comparable sportsbook quotes for the 304 were collected in this study.

## Chronology and verification

Standalone search used six rolling whole-card folds across 2022–2024. Markets used August–December 2025 expanding folds. Each candidate fit its trees and calibration on rows earlier than its validation fold. Multiple trials share the same historical development window, so its best scores measure selection fit. The report separately compares 2025–April 25 confirmation. For the 304 newer fights, the trees, calibration, market corrections, and fighter histories were frozen at April 25. Earlier results within those 304 were unavailable to later forecasts. Prediction hashes were written before reading their archived winner ledger. The audit recomputes all accuracy, Brier, log loss, and AUC values from the saved probabilities and verifies each quote timestamp. Prior rounds examined this cohort, so these remain retrospective results.

The public archive probe returned 2025–2026 records when queried for 2023 and 2024 and no records whose close dates actually fell in those years. The newer quote ledger records 269 usable matches, 30 missing market matches, two ambiguous markets, and three missing schedule matches. Sportsbook prices are de-margined closing proxies with no exact quote timestamp. Their transfer contribution should be evaluated with that information-time difference in mind.

- [Protocol](protocol.md), [locked model selection and blend weights](evidence/lock.json), [tree trial ledgers and seed checks](evidence/trials.tar.gz), and [input snapshots](evidence/snapshots.tar.gz).
- [Historical metrics and intervals](evidence/historical_results.json), [historical forecasts](evidence/historical_predictions.csv), [newer metrics and intervals](evidence/external_results.json), and [newer forecasts saved before scoring](evidence/external_predictions_before_labels.csv).
- [Kalshi quote coverage ledger](evidence/external_quotes.csv), [prediction seal](evidence/external_prediction_manifest.json), and [independent audit and odds-input diagnostics](evidence/audit.json).

## Reproduce the archived audit

From the repository root, verify in a temporary directory. These sources and evidence come from this local study. Load only trusted model files.

```sh
study_dir=artifacts/research/ukab_autoresearch_v1
audit_dir="$(mktemp -d)"
cp "$study_dir/evidence/"*.json "$study_dir/evidence/"*.csv \
   "$study_dir/evidence/frozen_models.joblib" "$audit_dir/"
tar -xzf "$study_dir/evidence/trials.tar.gz" -C "$audit_dir"
tar -xzf "$study_dir/evidence/snapshots.tar.gz" -C "$audit_dir"
uv run --frozen python "$study_dir/audit.py" --run "$audit_dir"
```

The snapshots contain the pre-cutoff development rows and the 304 outcome-free feature rows. To run original search commands, supply `search.py` the family, venue, type, seed and budget from each archived trial summary, plus fresh ledger and output paths. The archived odds and split are fixed for this comparison.
