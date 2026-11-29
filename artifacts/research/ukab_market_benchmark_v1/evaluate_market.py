"""Compare saved model predictions, market probabilities and simulated execution."""
import csv
import json
from collections import Counter,defaultdict
from decimal import Decimal,ROUND_CEILING
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from collect import HERE,RAW
from match_quotes import STUDY

TINY=1e-9

def load(s):return json.loads((RAW/s).read_text())

def pick(p):return int(p>=.5)

def soft_losses(y,p):
    y=np.asarray(y)
    p=np.clip(p,TINY,1-TINY)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))

def stats(y,p):
    p,y=np.asarray(p),np.asarray(y)
    hit=(p>=.5)==y
    c=np.maximum(p,1-p)
    return dict(n=len(y),correct=int(hit.sum()),accuracy=float(hit.mean()),
                brier=float(np.mean((p-y)**2)),log_loss=float(soft_losses(y,p).mean()),
                auc=float(roc_auc_score(y,p)),avg_confidence=float(c.mean()))

def confidence(y,p):
    y,p=np.asarray(y),np.asarray(p)
    c=np.maximum(p,1-p)
    hit=(p>=.5)==y
    result=[]
    for x,z in zip((.5,.55,.60,.70,.80,.90),(.55,.60,.70,.80,.90,1.01),strict=True):
        mask=(c>=x)&(c<z)
        if mask.any():
            result.append(dict(low=x,high=min(z,1),n=int(mask.sum()),
                correct=int(hit[mask].sum()),mean_confidence=float(c[mask].mean()),
                win_rate=float(hit[mask].mean())))
    return result

def bootstrap_indices(days, repeats=3000):
    groups=[np.flatnonzero(np.array(days)==d) for d in sorted(set(days))]
    rng=np.random.default_rng(207)
    for _ in range(repeats):
        yield np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])

def ci(values):
    return [float(v) for v in np.quantile(values,[.025,.975],axis=0)]

def paired(y,p,q,days):
    hit_p=(p>=.5)==y
    hit_q=(q>=.5)==y
    v=np.c_[hit_p.astype(float)-hit_q,(p-y)**2-(q-y)**2,soft_losses(y,p)-soft_losses(y,q)]
    iv=np.quantile([v[i].mean(axis=0) for i in bootstrap_indices(days)],[.025,.975],axis=0)
    return {k:dict(delta=float(v[:,j].mean()),ci95=list(iv[:,j])) for j,k in enumerate(['accuracy','brier','log_loss'])}

def fee(p):
    cost=Decimal(str(p))
    return float((Decimal('0.07')*cost*(1-cost)).quantize(Decimal('.01'),rounding=ROUND_CEILING))

def trade(r,side):
    ask = r['ask_a'] if side else r['ask_b']
    estimated = r['p'] if side else 1-r['p']
    paid=ask+fee(ask)
    return dict(day=r['day'],id=r['id'],fighter=r['a'] if side else r['b'],
                p=estimated,ask=ask,fee=fee(ask),paid=paid,edge=estimated-paid,
                win=int(side==r['y']),profit=int(side==r['y'])-paid)

def roi(orders):
    if not orders:return dict(n=0)
    paid=np.array([x['paid'] for x in orders])
    hits=np.array([x['win'] for x in orders])
    profit=hits-paid
    slip=np.array([min(.99,x['ask']+.01)+fee(min(.99,x['ask']+.01)) for x in orders])
    days=[x['day'] for x in orders]
    return dict(n=len(orders),event_count=len(set(days)),won=int(hits.sum()),risk=float(paid.sum()),
                profit=float(profit.sum()),roi=float(profit.sum()/paid.sum()),
                roi_ci95=ci([profit[i].sum()/paid[i].sum() for i in bootstrap_indices(days)]),
                mean_forecast_edge=float(np.mean([x['edge'] for x in orders])),
                roi_without_fee=float((hits.sum()-sum(x['ask'] for x in orders))/sum(x['ask'] for x in orders)),
                roi_with_extra_cent=float((hits.sum()-slip.sum())/slip.sum()))

def benchmark(data):
    rs=[r for r in data if r['reason']=='Scored']
    days=[r['day'] for r in rs]
    y,p,q=[np.array([r[k] for r in rs]) for k in ('y','p','market_p_a')]
    blend=.25*p+.75*q
    different=(p>=.5)!=(q>=.5)
    pside=(p>=.5).astype(int)
    aligned=np.where(pside==1,q,1-q)
    pc=np.maximum(p,1-p)
    return dict(coverage=dict(n=len(rs),total=len(data),events=len(set(days)),
                                excluded=dict(Counter(r['reason'] for r in data if r['reason']!='Scored')),
                                date_min=min(days),date_max=max(days)),
                model=stats(y,p),market=stats(y,q),fixed_25pct_model_blend=stats(y,blend),
                model_minus_market=paired(y,p,q,days),blend_minus_market=paired(y,blend,q,days),
                model_confidence=confidence(y,p),market_confidence=confidence(y,q),
                disagreement=dict(n=int(different.sum()),
                    model_correct=int(((p>=.5)==y)[different].sum()),
                    market_correct=int(((q>=.5)==y)[different].sum()),
                    mean_model_pick_confidence=float(pc[different].mean()),
                    mean_market_prob_of_model_pick=float(aligned[different].mean())))

def write_csv(path,rs):
    fields=list(dict.fromkeys(k for r in rs for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rs)

def main():
    kalshi=load('kalshi_quotes.json')
    books=load('sportsbook_quotes.json')
    assert len(kalshi)==len(books)==571
    for r in kalshi:
        if r['reason']=='Scored':
            from datetime import datetime,timedelta
            t,c,s=map(datetime.fromisoformat,(r['quote_utc'],r['cutoff_utc'],r['espn_start_utc']))
            assert c-timedelta(minutes=30)<t<=c==s-timedelta(hours=2)
        assert r['day']<='2026-04-25'
    ks=benchmark(kalshi)
    bs=benchmark(books)
    common={r['id'] for r in books if r['reason']=='Scored'} & {r['id'] for r in kalshi if r['reason']=='Scored'}
    strategies=defaultdict(list)
    audit_orders=[]
    for r in kalshi:
        if r['reason']!='Scored':continue
        strategies['model_winner_all'].append(trade(r,pick(r['p'])))
        strategies['market_favorite_all'].append(trade(r,pick(r['market_p_a'])))
        best=max([trade(r,True),trade(r,False)],key=lambda z:z['edge'])
        for threshold in (.05,.10):
            if best['edge']>=threshold:
                strategies[f'any_side_{round(threshold*100)}pp'].append(best)
        audit_orders.append(dict(best,qualified_5pp=best['edge']>=.05,qualified_10pp=best['edge']>=.10))
    write_csv(HERE/'simulated_best_value_by_fight.csv',audit_orders)
    book_byid={r['id']:r for r in books}
    joined=[]
    for r in kalshi:
        b=book_byid[r['id']]
        if r['reason']=='Scored':
            a=int(r['p']>=.5)
            k_trade=trade(r,a)
            cmp={'kalshi_favorite':r['a'] if pick(r['market_p_a']) else r['b'],
                 'kalshi_prob_of_model_pick': r['market_p_a'] if a else 1-r['market_p_a'],
                 'model_pick_ask':k_trade['ask'],'model_pick_fee':k_trade['fee'],
                 'model_pick_net_edge':k_trade['edge'],'model_pick_net_pnl':k_trade['profit']}
        else:cmp={}
        joined.append(dict(r,**cmp,model_pick=r['a'] if pick(r['p']) else r['b'],
            model_confidence=max(r['p'],1-r['p']),winner=r['a'] if r['y'] else r['b'],
            model_correct=pick(r['p'])==r['y'],sportsbook_status=b['reason'],
            sportsbook_prob_a=b.get('market_p_a'),sportsbook_book_count=b.get('book_count',0),
            sportsbook_url=b.get('url',''),
            sportsbook_closing_odds=json.dumps(b.get('books',{}),separators=(',',':'))))
    write_csv(HERE/'fight_by_fight_market_comparison.csv',joined)
    report=dict(model='rolling_frozen_weights',prediction_source_sha256=hashlib.sha256((STUDY/'historical_check_predictions.csv').read_bytes()).hexdigest(),
                kalshi=ks,sportsbook=bs,common_n=len(common),
                common_subset=dict(kalshi=benchmark([r for r in kalshi if r['id'] in common]),
                                   sportsbook=benchmark([r for r in books if r['id'] in common])),
                kalshi_hypothetical={k:roi(v) for k,v in strategies.items()})
    (HERE/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for k in ('kalshi','sportsbook','kalshi_hypothetical'):
        d=report[k]
        print(k,{f:v for f,v in d.items() if f not in ('model_confidence','market_confidence')})
if __name__=='__main__':main()
