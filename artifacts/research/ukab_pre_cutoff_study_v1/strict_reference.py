"""Run the f699b13 frozen comparator with an April 25 fighter history cap.

The matchup feature formula is copied from f699b13 build_training_features;
persistence and winner lookup are removed for label-blind external scoring.
"""
from datetime import timedelta
from typing import Any

from sqlalchemy import text
from ukab.app.core.sa_db import get_engine
from ukab.app.services import phase3_snapshots as snapshots
from ukab.app.services.phase3_training_features import _diff, _round, _to_float, _reach_stance_interaction
from ukab.app.services.phase4_dataset import _neutralize_row
from ukab.app.services.phase4_ensemble import EnsembleBundle
from features import CUTOFF

def matchup_row(bout, snap_a, snap_b):
    bout_id, fighter_a_id, fighter_b_id = (bout[k] for k in ('id','a','b'))
    label = 0  # placeholder required by the legacy neutral orientation transform
    bout = {'event_id': 0, 'event_date': bout['day']}
    a_low = bool(
        int(snap_a["prior_bouts_count"]) < 3
        or float(snap_a["prior_ufc_minutes"]) < 30.0
    )
    b_low = bool(
        int(snap_b["prior_bouts_count"]) < 3
        or float(snap_b["prior_ufc_minutes"]) < 30.0
    )

    row: dict[str, Any] = {
        "bout_id": bout_id,
        "event_id": int(bout["event_id"]),
        "event_date": bout["event_date"],
        "fighter_a_id": fighter_a_id,
        "fighter_b_id": fighter_b_id,
        "label_fighter_a_win": label,
        "fighter_a_prior_bouts_count": int(snap_a["prior_bouts_count"]),
        "fighter_b_prior_bouts_count": int(snap_b["prior_bouts_count"]),
        "fighter_a_prior_ufc_minutes": float(snap_a["prior_ufc_minutes"]),
        "fighter_b_prior_ufc_minutes": float(snap_b["prior_ufc_minutes"]),
        "age_diff": _diff(snap_a["age_years"], snap_b["age_years"]),
        "height_cm_diff": _diff(snap_a["height_cm"], snap_b["height_cm"]),
        "reach_cm_diff": _diff(snap_a["reach_cm"], snap_b["reach_cm"]),
        "prior_bouts_count_diff": _diff(
            snap_a["prior_bouts_count"], snap_b["prior_bouts_count"]
        ),
        "prior_ufc_minutes_diff": _diff(
            snap_a["prior_ufc_minutes"], snap_b["prior_ufc_minutes"]
        ),
        "days_since_last_fight_diff": _diff(
            snap_a["days_since_last_fight"], snap_b["days_since_last_fight"]
        ),
        "win_streak_diff": _diff(
            snap_a["current_win_streak"], snap_b["current_win_streak"]
        ),
        "loss_streak_diff": _diff(
            snap_a["current_loss_streak"], snap_b["current_loss_streak"]
        ),
        "sig_str_landed_per_min_diff": _diff(
            snap_a["sig_str_landed_per_min"], snap_b["sig_str_landed_per_min"]
        ),
        "sig_str_absorbed_per_min_diff": _diff(
            snap_a["sig_str_absorbed_per_min"], snap_b["sig_str_absorbed_per_min"]
        ),
        "sig_str_differential_per_min_diff": _diff(
            snap_a["sig_str_differential_per_min"],
            snap_b["sig_str_differential_per_min"],
        ),
        "sig_str_accuracy_pct_diff": _diff(
            snap_a["sig_str_accuracy_pct"], snap_b["sig_str_accuracy_pct"]
        ),
        "kd_for_per_15_diff": _diff(snap_a["kd_for_per_15"], snap_b["kd_for_per_15"]),
        "kd_against_per_15_diff": _diff(
            snap_a["kd_against_per_15"], snap_b["kd_against_per_15"]
        ),
        "td_landed_per_15_diff": _diff(
            snap_a["td_landed_per_15"], snap_b["td_landed_per_15"]
        ),
        "td_accuracy_pct_diff": _diff(
            snap_a["td_accuracy_pct"], snap_b["td_accuracy_pct"]
        ),
        "td_absorbed_per_15_diff": _diff(
            snap_a["td_absorbed_per_15"], snap_b["td_absorbed_per_15"]
        ),
        "td_defense_proxy_pct_diff": _diff(
            snap_a["td_defense_proxy_pct"], snap_b["td_defense_proxy_pct"]
        ),
        "sub_att_per_15_diff": _diff(
            snap_a["sub_att_per_15"], snap_b["sub_att_per_15"]
        ),
        "late_vs_early_sig_str_ratio_diff": _diff(
            snap_a["late_vs_early_sig_str_ratio"], snap_b["late_vs_early_sig_str_ratio"]
        ),
        "title_bout_count_diff": _diff(
            snap_a["title_bout_count"], snap_b["title_bout_count"]
        ),
        "total_rounds_fought_diff": _diff(
            snap_a["total_rounds_fought"], snap_b["total_rounds_fought"]
        ),
        "striking_composite_v1_diff": _diff(
            snap_a["striking_composite_v1"], snap_b["striking_composite_v1"]
        ),
        "offensive_grappling_composite_v1_diff": _diff(
            snap_a["offensive_grappling_composite_v1"],
            snap_b["offensive_grappling_composite_v1"],
        ),
        "defensive_grappling_composite_v1_diff": _diff(
            snap_a["defensive_grappling_composite_v1"],
            snap_b["defensive_grappling_composite_v1"],
        ),
        "a_td_offense_x_b_td_defense": _round(
            _to_float(snap_a["td_landed_per_15"])
            * _to_float(snap_b["td_defense_proxy_pct"])
        ),
        "b_td_offense_x_a_td_defense": _round(
            _to_float(snap_b["td_landed_per_15"])
            * _to_float(snap_a["td_defense_proxy_pct"])
        ),
        "a_striking_x_b_striking_defense": _round(
            _to_float(snap_a["sig_str_landed_per_min"])
            * _to_float(snap_b["sig_str_defense_proxy_pct"])
        ),
        "b_striking_x_a_striking_defense": _round(
            _to_float(snap_b["sig_str_landed_per_min"])
            * _to_float(snap_a["sig_str_defense_proxy_pct"])
        ),
        "reach_diff_x_stance_open_flag": _reach_stance_interaction(snap_a, snap_b),
        "either_low_sample_flag": bool(a_low or b_low),
        "both_low_sample_flag": bool(a_low and b_low),
        "fighter_a_debut_flag": bool(int(snap_a["prior_bouts_count"]) == 0),
        "fighter_b_debut_flag": bool(int(snap_b["prior_bouts_count"]) == 0),
    }


    return row

def strict_reference(bundle_dir, target, known):
    from unittest.mock import patch
    legacy = EnsembleBundle.load(bundle_dir)
    uncapped = snapshots._get_prior_bouts

    def capped(connection, fighter_id, target_date):
        return uncapped(connection, fighter_id, min(target_date,CUTOFF+timedelta(days=1)))

    data = []
    with patch.object(snapshots,'_get_prior_bouts',capped), get_engine().connect() as c:
        c.execute(text('SET TRANSACTION READ ONLY'))
        for m in target:
            snaps = [snapshots._build_snapshot(c,bout_id=m['id'],event_id=0,
                     target_date=m['day'],fighter_id=m[side]) for side in ('a','b')]
            for side,s in zip(('a','b'),snaps,strict=True):
                if m[side] not in known:
                    s.update(age_years=None,height_cm=None,reach_cm=None,stance=None,weight_lb=None)
            r = matchup_row(m,*snaps)
            r.update(canonical_fighter_a_id=m['a'],canonical_fighter_b_id=m['b'],
                     canonical_fighter_a_name=m['name_a'],canonical_fighter_b_name=m['name_b'])
            r = _neutralize_row(r,legacy.columns)
            data.append(r)
    out = {}
    from ukab.app.services.phase4_ensemble import _predict_member
    raw_single = _predict_member(*legacy.single,data,legacy.columns)
    for pred,row,rs in zip(legacy.predict(data),data,raw_single,strict=True):
        vals = {k:pred[k] for k in ('p_ensemble_raw','p_ensemble_calibrated','p_single_calibrated')}
        vals['p_single_raw'] = float(rs)
        out[row['bout_id']] = {k:(1-v if row['was_flipped_from_canonical'] else v) for k,v in vals.items()}
    return out
