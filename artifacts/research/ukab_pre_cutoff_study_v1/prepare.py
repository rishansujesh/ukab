"""Prepare candidates and fixed-origin historical backtests with pre-cutoff data."""
import hashlib
import json
import pickle
from datetime import date, timedelta
from pathlib import Path

from features import CUTOFF, neutral_targets, produce, read_history

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / 'backtests' / 'frozen_20260425_20261121'
FOLD_STARTS = [date(y,m,1) for y in range(2022,2026) for m in (1,7)] + [date(2026,1,1)]
FOLD_ENDS = [x-timedelta(days=1) for x in FOLD_STARTS[1:]]+[CUTOFF]

if __name__ == '__main__':
    data = read_history()
    hist = data[0]
    saved = json.loads((OLD/'development_v2.json').read_text())
    modeling_ids = {r['bout_id'] for r in saved['rows']}
    del saved
    targets = neutral_targets([b for b in hist if b['id'] in modeling_ids],data[3])
    assert len(targets) == len(modeling_ids) == 5468
    labels = {b['id']: int(b['winner']==b['a']) for b in targets}
    assert all(b['winner'] in (b['a'],b['b']) for b in targets)
    # Metadata query outputs are stable ordered. Raw fight/round data contains no newer rows.
    history_file = HERE/'history_pre_cutoff.pkl'
    history_file.write_bytes(pickle.dumps(data, protocol=5))
    print('pre-cutoff source',len(data[0]),len(data[1]),len(data[2]),len(data[3]),flush=True)
    rolling = produce(*data,targets)
    print('rolling historical features',len(rolling),flush=True)
    strict = {}
    for start,end in zip(FOLD_STARTS,FOLD_ENDS,strict=True):
        batch = [b for b in targets if start<=b['day']<=end]
        strict[start] = produce(*data,batch,freeze=start-timedelta(days=1))
        print('strict historical fold',start,len(batch),flush=True)
    encoded = pickle.dumps((rolling,strict,labels), protocol=5)
    (HERE/'historical_features.pkl').write_bytes(encoded)
    print('feature archive sha256',hashlib.sha256(encoded).hexdigest(),flush=True)
