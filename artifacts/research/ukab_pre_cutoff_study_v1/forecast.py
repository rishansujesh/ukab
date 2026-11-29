"""Use the frozen challenger to forecast supplied matchups and report confidence.

Input is a JSON array of records with id, day (YYYY-MM-DD), a and b (UKAB
fighter IDs), name_a, name_b, weight_class, and title (true or false).
"""
from datetime import date
from pathlib import Path
import argparse
import hashlib
import json
import pickle

import joblib

from features import CUTOFF, neutral_targets, produce
from prepare import HERE
from study import predict

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matchups',type=Path)
    args=parser.parse_args()
    lock=json.loads((HERE/'freeze_manifest.json').read_text())
    for file in ('frozen_challenger.joblib','history_pre_cutoff.pkl','features.py','study.py'):
        assert hashlib.sha256((HERE/file).read_bytes()).hexdigest()==lock['file_checksums'][file]
    history=pickle.loads((HERE/'history_pre_cutoff.pkl').read_bytes())
    model=joblib.load(HERE/'frozen_challenger.joblib')
    targets=json.loads(args.matchups.read_text())
    for row in targets:
        row['day']=date.fromisoformat(row['day'])
        if row['day']<=CUTOFF or row['a']==row['b']:
            parser.error('Matchups require a date after the cutoff and two different fighter IDs.')
        if {'winner','outcome','rounds','seconds'} & row.keys():
            parser.error('Forecast input must contain only pre-fight matchup information.')
    if not targets or len({r['id'] for r in targets})!=len(targets):
        parser.error('At least one matchup and unique matchup IDs are required.')
    targets=neutral_targets(sorted(targets,key=lambda r:(r['day'],r['id'])),history[3])
    cases=produce(*history,targets,freeze=CUTOFF)
    q,raw,spread=predict(model,cases,model['method'])
    forecasts=[]
    for j,(t,p) in enumerate(zip(targets,q,strict=True)):
        forecasts.append(dict(id=t['id'],event_date=str(t['day']),fighter_a=t['name_a'],
            fighter_b=t['name_b'],p_a_win=float(p),p_b_win=float(1-p),
            pick=t['name_a'] if p>=.5 else t['name_b'],
            pick_confidence=float(max(p,1-p)),
            ensemble_spread=float(spread[j]) if spread is not None else None))
    print(json.dumps(forecasts,indent=2))
if __name__=='__main__':
    main()
