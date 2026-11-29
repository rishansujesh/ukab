"""Select candidates entirely within April 25, 2026 using event-date folds."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta, datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import pickle

import joblib
import numpy as np
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import CUTOFF
from prepare import FOLD_STARTS, HERE

EPS = 1e-6
CONFIDENCE = (.55,.60,.65,.70)
GROUPS = ('base','exp','ctx','shr','form','rating')

@dataclass(frozen=True)
class Config:
    name: str
    kind: str
    groups: tuple = GROUPS
    window_years: int = 0
    recency_half_life: int = 0
    cal_days: int = 182
    depth: int = 3
    trees: int = 300
    members: int = 1

    def columns(self, row):
        return sorted(k for k in row if k.split('_')[0] in self.groups)

def matrix(batch, columns):
    a, b = [np.array([[r[j][k] for k in columns] for r in batch],dtype=float) for j in (2,3)]
    return a,b

def midpoint_logit(p):
    return logit(np.clip(p,EPS,1-EPS))

def sym_predict(model, batch, columns):
    a,b = matrix(batch,columns)
    return (model.predict_proba(a)[:,1] + 1 - model.predict_proba(b)[:,1])/2

def fit_model(config, cases, labels, columns, seed, weights):
    assert max(r[1] for r in cases) <= CUTOFF
    a,b = matrix(cases,columns)
    x = np.concatenate((a,b))
    y = np.array([labels[r[0]] for r in cases])
    y = np.concatenate((y,1-y))
    weights = np.tile(weights,2)
    if config.kind == 'logistic':
        obj = make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),
                            StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
        return obj.fit(x,y,logisticregression__sample_weight=weights)
    obj = XGBClassifier(n_estimators=config.trees,max_depth=config.depth,learning_rate=.03,
                        min_child_weight=5,subsample=.85,colsample_bytree=.85,
                        reg_lambda=4,n_jobs=2,tree_method='hist',random_state=seed)
    return obj.fit(x,y,sample_weight=weights)

def probability(obj,p,cal):
    if cal == 'raw' or obj is None:
        return p
    if cal == 'sigmoid':
        # Symmetric one-parameter Platt scaling. Center held at 50%.
        return expit(obj*midpoint_logit(p))
    return np.clip((obj.predict(p)+1-obj.predict(1-p))/2,EPS,1-EPS)

def fit_bundle(config, rolling, labels, origin):
    if origin > CUTOFF+timedelta(days=1):
        raise ValueError('Training origin exceeds development cutoff')
    cal_start = origin-timedelta(days=config.cal_days)
    cal = [r for r in rolling if cal_start<=r[1]<origin]
    train = [r for r in rolling if r[1]<cal_start and (
             not config.window_years or (cal_start-r[1]).days <= 365*config.window_years)]
    assert max(r[1] for r in train)<min(r[1] for r in cal)<=max(r[1] for r in cal)<origin
    assert {r[0] for r in train}.isdisjoint(r[0] for r in cal)
    cols = config.columns(train[0][2])
    models = []
    if config.kind == 'elo':
        cal_raw = np.array([r[4] for r in cal])
    else:
        for j in range(config.members):
            seed = 42+107*j
            weights = np.array([2**(-(cal_start-r[1]).days/config.recency_half_life)
                        if config.recency_half_life else 1. for r in train])
            models.append(fit_model(config,train,labels,cols,seed,weights))
        cal_raw = np.mean([sym_predict(obj,cal,cols) for obj in models],axis=0)
    y = np.array([labels[r[0]] for r in cal])
    x_cal = np.concatenate([cal_raw,1-cal_raw])
    y_cal = np.concatenate([y,1-y])
    sig = LogisticRegression(fit_intercept=False,C=10).fit(midpoint_logit(x_cal).reshape(-1,1),y_cal)
    iso = IsotonicRegression(out_of_bounds='clip').fit(x_cal,y_cal)
    return {'config':config,'models':models,'columns':cols,'sigmoid':float(sig.coef_[0][0]),
            'isotonic':iso,'fit_ids':[r[0] for r in train],'cal_ids':[r[0] for r in cal],
            'train_min':str(train[0][1]),'train_max':str(train[-1][1]),
            'cal_min':str(cal[0][1]),'cal_max':str(cal[-1][1])}

def predict(bundle,batch,cal):
    models = bundle['models']
    if models:
        members = np.stack([sym_predict(m,batch,bundle['columns']) for m in models])
        p = members.mean(axis=0)
        sd = members.std(axis=0,ddof=1) if len(members)>1 else None
    else:
        p = np.array([r[4] for r in batch])
        sd = None
    return probability(bundle.get(cal),p,cal),p,sd

def metric(y,p):
    y = np.asarray(y)
    p = np.asarray(p)
    hit = (p>=.5)==y
    return dict(n=len(y),correct=int(hit.sum()),accuracy=float(hit.mean()),
                brier=brier_score_loss(y,p),log_loss=log_loss(y,p,labels=[0,1]),
                auc=roc_auc_score(y,p) if len(set(y))==2 else None)

def confidence(y,p):
    y,p = np.asarray(y),np.asarray(p)
    c = np.maximum(p,1-p)
    hits = (p>=.5)==y
    def summary(mask):
        n = int(mask.sum())
        return {'n':n,'coverage':n/len(y),'correct':int(hits[mask].sum()),
                'accuracy':float(hits[mask].mean()) if n else None,
                'mean_confidence':float(c[mask].mean()) if n else None}
    cutoffs = {str(t):summary(c >= t) for t in CONFIDENCE}
    bins = {f'{lo:.2f}-{hi:.2f}':summary((c>=lo)&(c<hi)) for lo,hi in [(0.5,.55),(.55,.6),(.6,.7),(.7,1.01)]}
    return {'cutoffs':cutoffs,'bins':bins}

def paired_bootstrap(y,p,q,days):
    """Descriptive percentile intervals from paired whole-date resampling."""
    y,p,q = map(np.asarray,(y,p,q))
    group = [np.flatnonzero(np.asarray(days)==d) for d in sorted(set(days))]
    rng = np.random.default_rng(117)
    p,q = np.clip(p,EPS,1-EPS),np.clip(q,EPS,1-EPS)
    loss = lambda z: -y*np.log(z)-(1-y)*np.log(1-z)
    cols = np.column_stack(((p-y)**2-(q-y)**2,loss(p)-loss(q),
                           ((p>=.5)==y).astype(int)-((q>=.5)==y).astype(int)))
    boot = [cols[np.concatenate([group[j] for j in rng.integers(len(group),size=len(group))])].mean(axis=0)
            for _ in range(1500)]
    return {name:[float(x) for x in np.quantile(boot,[.025,.975],axis=0)[:,i]]
            for i,name in enumerate(('brier','log_loss','accuracy'))}

def write_json(file,value):
    file.write_text(json.dumps(value,indent=2,default=str,allow_nan=False)+'\n')

def configurations():
    return [Config('elo','elo',('rating',)),
            Config('logistic_career','logistic',('base','exp','ctx')),
            Config('logistic_full','logistic'),
            Config('xgb_career','xgb',('base','exp','ctx')),
            Config('xgb_career_elo','xgb',('base','exp','ctx','rating')),
            Config('xgb_career_shrink','xgb',('base','exp','ctx','shr')),
            Config('xgb_career_recent','xgb',('base','exp','ctx','form')),
            Config('xgb_full_without_ratings','xgb',('base','exp','ctx','shr','form')),
            Config('xgb_full_without_shrink','xgb',('base','exp','ctx','form','rating')),
            Config('xgb_full_without_recent','xgb',('base','exp','ctx','shr','rating')),
            Config('xgb_full','xgb'),
            Config('xgb_full_6y','xgb',window_years=6),
            Config('xgb_full_weighted','xgb',recency_half_life=1095),
            Config('xgb_full_12mo_cal','xgb',cal_days=365),
            Config('xgb_full_shallow','xgb',depth=2,trees=250),
            Config('xgb_full_ensemble','xgb',members=5)]

def feedback(p, y, days, lr=.05):
    """Historical simulation. Adjust calibration slope after a whole card settles."""
    x = midpoint_logit(p)
    step, out = 1.,np.empty_like(p)
    for day in sorted(set(days)):
        mask = np.array(days)==day
        out[mask] = expit(step*x[mask])
        gradient = np.mean((out[mask]-y[mask])*x[mask])+.1*(step-1.)
        step = np.clip(step-lr*gradient,.4,1.7)
    return out

if __name__=='__main__':
    rolling,strict,labels=pickle.loads((HERE/'historical_features.pkl').read_bytes())
    assert max(r[1] for r in rolling)<=CUTOFF
    selection_folds=FOLD_STARTS[:6]
    check_folds=FOLD_STARTS[6:]
    assert set(selection_folds).isdisjoint(check_folds)
    leaderboard, prediction_rows = [],[]
    cfgs=configurations()
    for cfg in cfgs:
        by_method = {m:[] for m in ('raw','sigmoid','isotonic')}
        for origin in selection_folds:
            batch=strict[origin]
            bundle=fit_bundle(cfg,rolling,labels,origin)
            for method in by_method:
                q,_,_=predict(bundle,batch,method)
                by_method[method].extend((r[0],str(r[1]),float(p),labels[r[0]]) for r,p in zip(batch,q,strict=True))
        lines=[]
        for method,records in by_method.items():
            t=np.array([(e[2],e[3]) for e in records])
            folds={str(origin):metric([labels[r[0]] for r in strict[origin]],
                            [x[2] for x in records if str(origin)<=x[1]<
                             str(FOLD_STARTS[FOLD_STARTS.index(origin)+1])]) for origin in selection_folds}
            info = {'name':cfg.name,'method':method,**metric(t[:,1],t[:,0]),'folds':folds}
            lines.append(info)
            prediction_rows.extend((cfg.name,method,*r) for r in records)
        leaderboard.extend(lines)
        best=min(lines,key=lambda x:x['log_loss'])
        print(cfg.name,best['method'],round(best['log_loss'],5),round(best['accuracy'],4),flush=True)
    chosen=min(leaderboard,key=lambda x:x['log_loss'])
    cfg=next(c for c in cfgs if c.name==chosen['name'])
    method=chosen['method']
    check={'strict':[],'rolling_frozen_weights':[],'rolling_with_online_calibration':[],'elo_strict':[],'coin_flip':[]}
    roll_by_id={r[0]:r for r in rolling}
    for origin in check_folds:
        batch=strict[origin]
        days=[r[1] for r in batch]
        y=np.array([labels[r[0]] for r in batch])
        b=fit_bundle(cfg,rolling,labels,origin)
        q,_,_=predict(b,batch,method)
        r,_,_=predict(b,[roll_by_id[x[0]] for x in batch],method)
        alternatives={'strict':q,'rolling_frozen_weights':r,
                      'rolling_with_online_calibration':feedback(r,y,days),
                      'elo_strict':np.array([t[4] for t in batch]),'coin_flip':np.full(len(batch),.5)}
        print('Locked historical check',origin,metric(y,q),flush=True)
        for name,p in alternatives.items():
            check[name].extend((t[0],str(t[1]),float(v),labels[t[0]]) for t,v in zip(batch,p,strict=True))
    check_report={}
    for name,r in check.items():
        y=[t[3] for t in r]
        p=[t[2] for t in r]
        check_report[name]={**metric(y,p),'confidence':confidence(y,p)}
    write_json(HERE/'development_metrics.json',
               {'selection':leaderboard,'chosen':{'config':asdict(cfg),'method':method},
                'historical_check':check_report})
    for fname,data in [('historical_selection_predictions.csv',prediction_rows),
                       ('historical_check_predictions.csv',[(m,'',*r) for m,s in check.items() for r in s])]:
        with (HERE/fname).open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(('model','calibration','bout_id','event_date','p_a','outcome_a'))
            w.writerows(data)
    final=fit_bundle(cfg,rolling,labels,CUTOFF+timedelta(days=1))
    final['method']=method
    final['config']=asdict(cfg)
    model_file=HERE/'frozen_challenger.joblib'
    joblib.dump(final,model_file)
    names=['protocol.txt','features.py','prepare.py','study.py','strict_reference.py','score_external.py',
           'history_pre_cutoff.pkl','historical_features.pkl','frozen_challenger.joblib','development_metrics.json']
    lock={'created_utc':datetime.now(timezone.utc).isoformat(),'cutoff':str(CUTOFF),
          'candidate':asdict(cfg),'calibration':method,
          'fit_count':len(final['fit_ids']),'calibration_count':len(final['cal_ids']),
          **{k:final[k] for k in ('train_min','train_max','cal_min','cal_max')},
          'file_checksums':{n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}}
    write_json(HERE/'freeze_manifest.json',lock)
    print('FROZEN', lock,flush=True)
