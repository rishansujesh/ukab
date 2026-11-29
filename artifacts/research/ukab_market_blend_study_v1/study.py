"""Chronological market blend research from frozen UKAB forecasts."""
from __future__ import annotations

from collections import defaultdict
import csv
from decimal import Decimal, ROUND_CEILING
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'ukab_market_benchmark_v1'/'fight_by_fight_market_comparison.csv'
FEATURES=HERE.parent/'ukab_pre_cutoff_study_v1'/'historical_features.pkl'
FIRST_VALID='2025-08'
TEST_START='2026-01-01'
END='2026-04-25'
VENUES={'kalshi':('reason','market_p_a'),'sportsbook':('sportsbook_status','sportsbook_prob_a')}
MARKET=('market_raw','market_slope','market_curve')
HYBRID=('linear_10','linear_25','linear_50','logit_10','logit_25','logit_50','confidence_weighted',
        'fitted_linear','fitted_logit','residual_stack','gated_residual','ratings_overlay','full_overlay')
PENALTY=.02

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def read_data(venue):
    status,price=VENUES[venue]
    rolling,_,labels=pickle.loads(FEATURES.read_bytes())
    feat={r[0]:r for r in rolling}
    out=[]
    with SOURCE.open() as f:
        for r in csv.DictReader(f):
            if r[status]!='Scored':continue
            i=int(r['id'])
            data=feat[i]
            x,reverse=data[2:4]
            a=int(r['y'])
            assert i in labels and a==labels[i] and r['day']==str(data[1]) and r['day']<=END
            # All overlay columns are pre-fight and antisymmetric under swapping A and B.
            def margin(key,scale):
                assert np.isclose(x[key],-reverse[key],equal_nan=True)
                return float(np.clip(np.nan_to_num(x[key])/scale,-3,3))
            z=[margin('rating_elo',170), margin('rating_division_elo',170),
               margin('rating_opponent_adjusted_win_rate',.25),
               margin('rating_striking_residual',2)-margin('rating_absorbing_residual',2)]
            out.append(dict(id=i,day=r['day'],winner_a=a,model=float(r['p']),market=float(r[price]),
                            a=r['a'],b=r['b'],ratings=z,
                            ask_a=float(r['ask_a']) if r['ask_a'] else None,
                            ask_b=float(r['ask_b']) if r['ask_b'] else None))
    assert len(out)==len({r['id'] for r in out})
    return sorted(out,key=lambda r:(r['day'],r['id']))

def probability(r,k):
    return np.array([x[k] for x in r],dtype=float)

def logits(p):return logit(np.clip(p,.0001,.9999))

def loss(y,p):
    p=np.clip(p,1e-8,1-1e-8)
    return -y*np.log(p)-(1-y)*np.log1p(-p)

def basis(method, rows, m, u):
    z=logits(m)
    d=logits(u)-z
    if method=='market_slope':return np.c_[z]
    if method=='market_curve':return np.c_[z,z*np.abs(z)/3]
    if method=='residual_stack':return np.c_[z,d]
    if method=='gated_residual':
        agree=(m-.5)*(u-.5)>=0
        return np.c_[z,d*agree,d*~agree]
    if method=='ratings_overlay':return np.c_[z,np.array([r['ratings'] for r in rows])]
    if method=='full_overlay':return np.c_[z,d,np.array([r['ratings'] for r in rows])]
    raise KeyError(method)

def fit(method,rows):
    if method=='market_raw' or method.startswith(('linear_','logit_')) or method=='confidence_weighted':
        return []
    m,u,y=(probability(rows,k) for k in ('market','model','winner_a'))
    if method in ('fitted_linear','fitted_logit'):
        x0=np.array([0.])
        bounds=[(0.,1.)]
        x=None
    else:
        x=basis(method,rows,m,u)
        x0=np.r_[1.,np.zeros(x.shape[1]-1)]
        bounds=[(.35,1.9)]+[(-.60,.60)]*(len(x0)-1)
        if method in ('residual_stack','gated_residual','full_overlay'):
            i=2 if method!='gated_residual' else len(x0)
            bounds[1:i]=[(0.,.85)]*(i-1)
        if method=='market_curve':
            # Keep slopes monotone on the clipped domain.
            bounds[1]=(-.05,.20)
    def goal(w):
        if method=='fitted_linear':q=m+w[0]*(u-m)
        elif method=='fitted_logit':q=expit(logits(m)+w[0]*(logits(u)-logits(m)))
        else:q=expit(x@w)
        return np.mean(loss(y,q)) + PENALTY*np.sum((w-x0)**2)
    opt=minimize(goal,x0,bounds=bounds,method='L-BFGS-B',options={'ftol':1e-12})
    if not opt.success:raise RuntimeError((method,opt.message))
    return opt.x.tolist()

def forecast(method,coef,rows):
    m,u=(probability(rows,k) for k in ('market','model'))
    if method=='market_raw': return m
    if method=='ukab_only':return u
    if method.startswith(('linear_','logit_')):
        w=int(method.split('_')[1])/100
        if method.startswith('linear_'):return m+w*(u-m)
        return expit(logits(m)+w*(logits(u)-logits(m)))
    if method=='confidence_weighted':
        # Put less model weight on larger market favorites, bounded at 10–35%.
        w=.10+.25*(1-np.abs(2*m-1))
        return m+w*(u-m)
    if method=='fitted_linear':return m+coef[0]*(u-m)
    if method=='fitted_logit':return expit(logits(m)+coef[0]*(logits(u)-logits(m)))
    return expit(basis(method,rows,m,u)@np.array(coef))

def score(y,p):
    correct=(p>=.5)==y
    return dict(n=len(p),correct=int(correct.sum()),accuracy=float(correct.mean()),
                log_loss=float(np.mean(loss(y,p))),brier=float(np.mean((p-y)**2)),
                auc=float(roc_auc_score(y,p)))

def resamples(days):
    ds=np.array(days)
    g=[np.flatnonzero(ds==d) for d in sorted(set(ds))]
    rng=np.random.default_rng(165)
    for _ in range(3000):
        yield np.concatenate([g[i] for i in rng.integers(len(g),size=len(g))])

def delta(y,p,q,days):
    x=np.c_[loss(y,p)-loss(y,q),(p-y)**2-(q-y)**2,((p>=.5)==y).astype(int)-((q>=.5)==y)]
    values=np.array([x[i].mean(axis=0) for i in resamples(days)])
    return {k:dict(diff=float(x[:,j].mean()),ci95=np.quantile(values[:,j],[.025,.975]).tolist())
            for j,k in enumerate(('log_loss','brier','accuracy'))}

def fee(p):
    p=Decimal(str(p))
    return float((Decimal('.07')*p*(1-p)).quantize(Decimal('.01'),rounding=ROUND_CEILING))

def replay(rows,qs,threshold=.05):
    skip=0
    results=[]
    for r,p in zip(rows,qs,strict=True):
        a,b=r['ask_a'],r['ask_b']
        ea,eb=p-a-fee(a),1-p-b-fee(b)
        side=int(ea>=eb)
        ask=a if side else b
        edge=max(ea,eb)
        if edge<threshold:
            skip+=1
            continue
        realized=int(side==r['winner_a'])
        cost=ask+fee(ask)
        slipped=min(.99,ask+.01)
        results.append((r['day'],realized,cost,slipped+fee(slipped)))
    if not results:return {'contracts':0,'skipped':skip}
    days,w,c,s=zip(*results)
    w,c,s=map(np.array,(w,c,s))
    return dict(contracts=len(w),correct=int(w.sum()),skipped=skip,
                profit=float(sum(w-c)),cost=float(sum(c)),roi=float(sum(w-c)/sum(c)),
                roi_plus_cent=float(sum(w-s)/sum(s)),
                roi_ci95=np.quantile([sum(w[i]-c[i])/sum(c[i]) for i in resamples(days)],[.025,.975]).tolist())

def select():
    lock={}
    for venue in VENUES:
        r=[x for x in read_data(venue) if x['day']<TEST_START]
        months=sorted({x['day'][:7] for x in r if x['day'][:7]>=FIRST_VALID})
        metrics={}
        weights={}
        for method in (*MARKET,*HYBRID,'ukab_only'):
            estim,ys,ds=[],[],[]
            fold_weights={}
            for month in months:
                train=[x for x in r if x['day'][:7]<month]
                test=[x for x in r if x['day'][:7]==month]
                assert max(x['day'] for x in train)<min(x['day'] for x in test)
                coef=fit(method,train) if method!='ukab_only' else []
                q=forecast(method,coef,test)
                estim.extend(q)
                ys.extend(probability(test,'winner_a'))
                ds.extend(x['day'] for x in test)
                fold_weights[month]={'n_train':len(train),'n_test':len(test),'weights':coef}
            metrics[method]=score(np.array(ys),np.array(estim))
            weights[method]={'monthly':fold_weights,'final':fit(method,r) if method!='ukab_only' else []}
        raw=min(MARKET,key=lambda x:metrics[x]['log_loss'])
        challenger=min(HYBRID,key=lambda x:metrics[x]['log_loss'])
        lock[venue]=dict(n_fit=len(r),fit_through=max(x['day'] for x in r),
                         dates_through='2025-12-31',market_control=raw,challenger=challenger,
                         validation=metrics,weights=weights)
    write_json(HERE/'selection_lock.json',dict(venues=lock,hashes={str(p):digest(p) for p in
        (SOURCE,FEATURES,HERE/'study.py',HERE/'protocol.txt')}))
    print({k:(v['market_control'],v['challenger'],v['validation'][v['challenger']]['log_loss'])
           for k,v in lock.items()})

def evaluate():
    lock=json.loads((HERE/'selection_lock.json').read_text())
    for name,h in lock['hashes'].items(): assert digest(Path(name))==h
    assert not (HERE/'evaluation.json').exists()
    out={}
    predictions=[]
    for venue,c in lock['venues'].items():
        rows=[r for r in read_data(venue) if r['day']>=TEST_START]
        assert c['fit_through']<min(r['day'] for r in rows)
        y=probability(rows,'winner_a')
        days=[r['day'] for r in rows]
        q={m:forecast(m,v['final'],rows) for m,v in c['weights'].items()}
        raw,ch,base=q['market_raw'],q[c['challenger']],q[c['market_control']]
        result=dict(n=len(rows),n_dates=len(set(days)),model=c['challenger'],market_control=c['market_control'],
                    all={m:score(y,p) for m,p in q.items()},
                    deltas={f'{title} vs {against}':delta(y,p,other,days) for title,p in
                        [('selected',ch),('fixed_25',q['linear_25']),('market_control',base)]
                        for against,other in [('raw_market',raw),('selected_market_control',base)]
                        if not (title=='market_control' and against=='selected_market_control')})
        if venue=='kalshi':
            result['replay']={k:replay(rows,p) for k,p in
                     [('raw_market',raw),('market_control',base),('selected',ch),
                      ('fixed_25',q['linear_25']),('ukab_only',q['ukab_only'])]}
        out[venue]=result
        for j,r in enumerate(rows):
            predictions.append(dict(venue=venue,id=r['id'],date=r['day'],fighter_a=r['a'],fighter_b=r['b'],
                    outcome_a=r['winner_a'],selected_model=c['challenger'],selected_market_control=c['market_control'],
                    **{k:float(v[j]) for k,v in q.items()}))
    with (HERE/'later_fight_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(predictions[0]))
        w.writeheader();w.writerows(predictions)
    write_json(HERE/'evaluation.json',out)
    for v,m in out.items():
        print(v,m['n'],m['market_control'],m['model'])
        for k in dict.fromkeys(['market_raw',m['market_control'],'linear_25',m['model']]):
            print(k,m['all'][k])
        print(m['deltas'])
        if 'replay' in m:print(m['replay'])

if __name__=='__main__':
    {'select':select,'evaluate':evaluate}[sys.argv[1]]()
