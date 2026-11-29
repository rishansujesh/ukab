"""Historical-only monthly model refresh using already settled event dates."""
from collections import defaultdict
from datetime import date
import csv
import json
import pickle

from features import CUTOFF
from prepare import FOLD_STARTS,HERE
from study import Config,fit_bundle,metric,predict,write_json

def main():
    lock=json.loads((HERE/'freeze_manifest.json').read_text())
    cfg=Config(**lock['candidate'])
    method=lock['calibration']
    rolling,strict,labels=pickle.loads((HERE/'historical_features.pkl').read_bytes())
    selected={r[0] for d in FOLD_STARTS[6:] for r in strict[d]}
    months=defaultdict(list)
    for r in rolling:
        if r[0] in selected:
            assert r[1]<=CUTOFF
            months[r[1].replace(day=1)].append(r)
    out=[]
    for origin,batch in sorted(months.items()):
        b=fit_bundle(cfg,rolling,labels,origin)
        assert date.fromisoformat(b['cal_max'])<min(r[1] for r in batch)
        assert not set(r[0] for r in batch).intersection(b['fit_ids']+b['cal_ids'])
        q,_,_=predict(b,batch,method)
        out.extend((r[0],str(r[1]),float(p),labels[r[0]]) for r,p in zip(batch,q,strict=True))
    assert {r[0] for r in out}==selected
    result={'monthly_refresh':metric([r[3] for r in out],[r[2] for r in out]),
            'month_count':len(months),'latest_label':max(r[1] for r in out)}
    write_json(HERE/'historical_monthly_refresh.json',result)
    with (HERE/'historical_monthly_refresh_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(('bout_id','event_date','p_a','outcome_a'))
        w.writerows(out)
    print(result,flush=True)
if __name__=='__main__':
    main()
