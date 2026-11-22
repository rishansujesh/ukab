# XGBoost Baseline (Pairwise Mirroring)

- Canonical fighter ordering bias is handled
- at training time with mirrored pairs.
- features_used: 38
- test_log_loss: 0.591665
- logistic_baseline_test_log_loss: 0.648596

## Top Feature Importances

- reach_diff_x_stance_open_flag: 0.187093
- reach_cm_diff: 0.080740
- striking_composite_v1_diff: 0.054073
- age_diff: 0.053503
- sig_str_differential_per_min_diff: 0.051498
- win_streak_diff: 0.034678
- td_landed_per_15_diff: 0.026233
- kd_against_per_15_diff: 0.024813
- total_rounds_fought_diff: 0.023244
- fighter_b_prior_ufc_minutes: 0.022483
- fighter_a_prior_ufc_minutes: 0.022404
- b_striking_x_a_striking_defense: 0.021865
- a_td_offense_x_b_td_defense: 0.021709
- a_striking_x_b_striking_defense: 0.021084
- b_td_offense_x_a_td_defense: 0.020013
