"""Score the predeclared strict external cohort once, after verifying the freeze."""
from datetime import date
import csv
import hashlib
import json
import pickle

import joblib
import numpy as np

from features import CUTOFF, neutral_targets, produce, read_external, read_labels
from prepare import HERE, OLD
from study import confidence, metric, paired_bootstrap, predict, write_json
from strict_reference import strict_reference

def main():
    output = HERE/'external_metrics.json'
    if output.exists():
        raise FileExistsError('The external cohort has already been scored for this freeze')
    lock = json.loads((HERE/'freeze_manifest.json').read_text())
    for fn, expected in lock['file_checksums'].items():
        assert hashlib.sha256((HERE/fn).read_bytes()).hexdigest() == expected, fn
    b = joblib.load(HERE/'frozen_challenger.joblib')
    assert date.fromisoformat(b['cal_max']) <= CUTOFF
    source_freeze = json.loads((OLD/'freeze.json').read_text())
    for fn, expected in source_freeze['files'].items():
        assert hashlib.sha256((OLD/fn).read_bytes()).hexdigest() == expected, fn
    with (OLD/'bout_coverage.csv').open() as f:
        eligible = {int(row['bout_id']) for row in csv.DictReader(f)
                    if row['disposition']=='eligible_scored'}
    assert len(eligible)==304
    assert eligible.isdisjoint(b['fit_ids']) and eligible.isdisjoint(b['cal_ids'])
    history = pickle.loads((HERE/'history_pre_cutoff.pkl').read_bytes())
    assert max(r['day'] for r in history[0]) <= CUTOFF
    targets = neutral_targets(read_external(eligible),history[3])
    cases = produce(*history,targets,freeze=CUTOFF)
    q,raw,sd = predict(b,cases,b['method'])
    known = {r[k] for r in history[0] for k in ('a','b')}
    reference = strict_reference(OLD/'ensemble',targets,known)
    assert len(q)==len(reference)==len(targets)
    assert [r[0] for r in cases]==[t['id'] for t in targets]
    by_model={'challenger':q,'historical_elo':np.array([r[4] for r in cases]),
              'coin_flip':np.full(len(q),.5)}
    for k in ('p_ensemble_raw','p_ensemble_calibrated','p_single_raw','p_single_calibrated'):
        by_model['incumbent_'+k[2:]] = np.array([reference[t['id']][k] for t in targets])
    with (HERE/'external_predictions_before_labels.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(('bout_id','event_date','fighter_a','fighter_b','pick','pick_confidence',
                    'challenger_raw','challenger_member_spread',*by_model))
        for i,t in enumerate(targets):
            pred_name = t['name_a'] if q[i]>=.5 else t['name_b']
            w.writerow((t['id'],t['day'],t['name_a'],t['name_b'],pred_name,max(q[i],1-q[i]),
                       raw[i],sd[i] if sd is not None else '',*(p[i] for p in by_model.values())))
    label_lock = hashlib.sha256((HERE/'external_predictions_before_labels.csv').read_bytes()).hexdigest()
    # Outcome columns are fetched only after the forecast artifact is on disk.
    labels = read_labels(eligible)
    assert all(labels[t['id']] in (t['a'],t['b']) for t in targets)
    y=np.array([int(labels[t['id']]==t['a']) for t in targets])
    dates=[str(t['day']) for t in targets]
    report={'evaluation_policy':'strict April 25 fight and result history cap',
            'date_min':min(dates),'date_max':max(dates),'events':len(set(dates)),
            'predictions_before_labels_sha256':label_lock,
            'models':{m:metric(y,p) for m,p in by_model.items()},
            'confidence':confidence(y,q),
            'paired_95_intervals_challenger_minus_reference':{
                  k:paired_bootstrap(y,q,p,dates) for k,p in by_model.items() if k.startswith('incumbent_')},
            'coverage':{'eligible':len(eligible),'scored':len(y),'source_completed':353}}
    with (HERE/'external_outcomes.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(('bout_id','winner','challenger_correct'))
        for i,t in enumerate(targets):
            w.writerow((t['id'],t['name_a'] if y[i] else t['name_b'],(q[i]>=.5)==y[i]))
    write_json(output,report)
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    main()
