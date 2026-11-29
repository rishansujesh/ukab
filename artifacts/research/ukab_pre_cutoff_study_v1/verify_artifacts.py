"""Reconcile saved predictions, outcomes, coverage, and frozen checksums."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from study import paired_bootstrap, metric, write_json
from prepare import HERE,OLD

def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def main():
    lock=json.loads((HERE/'freeze_manifest.json').read_text())
    for name,expected in lock['file_checksums'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected
    predictions=records(HERE/'external_predictions_before_labels.csv')
    outcomes={r['bout_id']:r for r in records(HERE/'external_outcomes.csv')}
    y,l,p=[],[],[]
    for r in predictions:
        outcome=outcomes[r['bout_id']]
        assert outcome['winner'] in (r['fighter_a'],r['fighter_b'])
        assert (r['pick']==outcome['winner']) == (outcome['challenger_correct']=='True')
        prob=float(r['challenger'])
        assert abs(max(prob,1-prob)-float(r['pick_confidence']))<1e-7
        p.append(prob)
        y.append(int(outcome['winner']==r['fighter_a']))
        l.append(r['event_date'])
    expected=json.loads((HERE/'external_metrics.json').read_text())
    assert hashlib.sha256((HERE/'external_predictions_before_labels.csv').read_bytes()).hexdigest() == expected['predictions_before_labels_sha256']
    assert set(outcomes)=={r['bout_id'] for r in predictions}
    assert len(outcomes)==len(predictions)==304
    assert len(set(l))==28
    computed = metric(y,p)
    assert all(abs(computed[k]-expected['models']['challenger'][k])<1e-7 for k in computed)
    original={r['bout_id']:r for r in records(OLD/'evaluation/predictions.csv')}
    assert set(original)==set(outcomes)
    orig_prob=[]
    for row in predictions:
        old=original[row['bout_id']]
        same=old['model_fighter_a_name']==row['fighter_a']
        if not same:
            assert old['model_fighter_b_name']==row['fighter_a']
        recovered=int(old['label_model_fighter_a_win'])
        assert (recovered if same else 1-recovered)==int(outcomes[row['bout_id']]['winner']==row['fighter_a'])
        oldp=float(old['p_ensemble_raw'])
        orig_prob.append(oldp if same else 1-oldp)
    check=records(HERE/'historical_check_predictions.csv')
    monthly=records(HERE/'historical_monthly_refresh_predictions.csv')
    high={name:{r['bout_id']:r for r in check if r['model']==name}
           for name in ('strict','rolling_frozen_weights','rolling_with_online_calibration')}
    strict=list(high['strict'].values())
    ids=[r['bout_id'] for r in strict]
    yy=[int(r['outcome_a']) for r in strict]
    dates=[r['event_date'] for r in strict]
    rr={k:[float(v[i]['p_a']) for i in ids] for k,v in high.items()}
    monthly={r['bout_id']:r for r in monthly}
    assert set(ids)==set(monthly) and max(dates)=='2026-04-25'
    rr['monthly_refresh']=[float(monthly[i]['p_a']) for i in ids]
    deltas={k+' minus '+v:paired_bootstrap(yy,rr[k],rr[v],dates) for k,v in
            [('rolling_frozen_weights','strict'),('rolling_with_online_calibration','rolling_frozen_weights'),('monthly_refresh','rolling_frozen_weights')]}
    write_json(HERE/'verification.json',{'checksummed_frozen_files':len(lock['file_checksums']),
        'prediction_rows':len(predictions),'independently_recomputed_challenger':metric(y,p),
        'challenger_average_pick_confidence':mean(float(r['pick_confidence']) for r in predictions),
        'historical_feedback_paired_intervals':deltas,
        'prior_rolling_raw_comparison_for_context':metric(y,orig_prob),
        'strict_forecast_counts_by_date':Counter(l)})
    print('Audit verified coverage, outcome join, exact metrics and frozen files.')
if __name__=='__main__':
    main()
