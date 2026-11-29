"""Match public Kalshi quote data to the study bouts by participants and date."""
import csv
import json
import pickle
import re
import time
import unicodedata
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date,datetime,timedelta,timezone
import threading
import httpx

from collect import API, HERE, RAW, get, save

STUDY=HERE.parent/'ukab_pre_cutoff_study_v1'
# Aliases only for spelling/transliteration differences verified by card and opponent.
ALIASES={'abusupiyanmagomedov': 'abusmagomedov',
 'alexvolkanovski': 'alexandervolkanovski',
 'allenrockyfrye': 'allenfryejr',
 'bernardosopaj': 'benardosopaj',
 'billygoff': 'billyraygoff',
 'cameronrowston': 'camrowston',
 'carloslealmiranda': 'carlosleal',
 'christianduncan': 'christianleroyduncan',
 'christianquinonez': 'cristianquinonez',
 'christopherpadilla': 'chrispadilla',
 'danielgustavosantos': 'danielsantos',
 'danielhooker': 'danhooker',
 'gabrielgreen': 'gabegreen',
 'geoffreyneal': 'geoffneal',
 'georgetucotokkos': 'tucotokkos',
 'imanolrodriguezpillado': 'imanolrodriguez',
 'jakubwikacz': 'jakubwiklacz',
 'jesussantosaguilar': 'jesusaguilar',
 'jimcrute': 'jimmycrute',
 'josemariscal': 'chepemariscal',
 'josemigueldelgado': 'josedelgado',
 'khalilrountree': 'khalilrountreejr',
 'landonvannata': 'landovannata',
 'luanluizlacerda': 'luanlacerda',
 'michaelaswell': 'michaelaswelljr',
 'muhammadjonnaimov': 'muhammadnaimov',
 'myktybekorolbayuulu': 'myktybekorolbai',
 'paulohenriquecosta': 'paulocosta',
 'raffaelcerqueira': 'rafaelcerqueira',
 'robertruchaa': 'robertruchala',
 'sergeyspivak': 'sergheispivac',
 'sharabutdinmagomedov': 'sharamagomedov',
 'soyoungyou': 'suyoungyou',
 'tycolemiller': 'tymiller',
 'viniciusdeoliveira': 'viniciusoliveira',
 'wesleyschultz': 'wesschultz'}
def norm(s):
    s=''.join(ch for ch in unicodedata.normalize('NFKD',s.casefold()) if not unicodedata.combining(ch))
    name=re.sub(r'[^a-z0-9]', '', s)
    return ALIASES.get(name,name)

def load_study():
    history,_,_,bios=pickle.loads((STUDY/'history_pre_cutoff.pkl').read_bytes())
    byid={b['id']:b for b in history}
    names={p['id']:p['full_name'] for p in bios}
    with (STUDY/'historical_check_predictions.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['model']=='rolling_frozen_weights']
    out=[]
    for r in rows:
        i=int(r['bout_id'])
        b=byid[i]
        a,z=sorted([b['a'],b['b']],key=lambda f:(' '.join(names[f].casefold().split()),f))
        assert str(b['day'])==r['event_date'] and (b['winner']==a)==bool(int(r['outcome_a']))
        out.append(dict(id=i,day=str(b['day']),a=names[a],b=names[z],y=int(r['outcome_a']),p=float(r['p_a'])))
    assert len(out)==len({r['id'] for r in out})==571
    return out

def read_events():
    scores=json.loads((RAW/'espn_events.json').read_text())
    es=[]
    for e in scores:
        times=[datetime.fromisoformat(e['date'])]
        pairs=set()
        for c in e['competitions']:
            if c.get('date'):
                times.append(datetime.fromisoformat(c['date']))
            fs=[o.get('athlete',{}).get('displayName') for o in c.get('competitors',[])]
            if len(fs)==2 and all(fs): pairs.add(frozenset(map(norm,fs)))
        es.append((e['name'],min(times),pairs,str(e['id'])))
    return es

def pair(a,b):
    return frozenset([norm(a),norm(b)])

def joined(study):
    ms=json.loads((RAW/'kalshi_markets.json').read_text())
    byevent=defaultdict(list)
    for m in ms:
        byevent[m['event_ticker']].append(m)
    bypair=defaultdict(list)
    for key,v in byevent.items():
        if len(v)!=2: continue
        bypair[pair(*(m['yes_sub_title'] for m in v))].append((key,v))
    espn=read_events()
    result=[]
    for r in study:
        d=date.fromisoformat(r['day'])
        fs=pair(r['a'],r['b'])
        es=[e for e in espn if abs((d-e[1].date()).days)<=1 and fs in e[2]]
        if len(es)!=1:
            result.append(dict(r,reason='No unique ESPN schedule')); continue
        ename, start,_,eid=es[0]
        cutoff=start-timedelta(hours=2)
        matched=[]
        for event,markets in bypair.get(fs,[]):
            close=min(datetime.fromisoformat(m['close_time']) for m in markets)
            if cutoff<close<start+timedelta(hours=30):
                matched.append((event,markets))
        extra=dict(espn_event=ename,espn_id=eid,espn_start_utc=start.isoformat(),
                   cutoff_utc=cutoff.isoformat())
        if len(matched)!=1:
            result.append(dict(r,**extra,reason='No unique Kalshi winner market')); continue
        event,markets=matched[0]
        p_a=next(m for m in markets if norm(m['yes_sub_title'])==norm(r['a']))
        p_b=next(m for m in markets if norm(m['yes_sub_title'])==norm(r['b']))
        if [p_a['result'],p_b['result']]!= (['yes','no'] if r['y'] else ['no','yes']):
            result.append(dict(r,**extra,reason='Kalshi result differs',kalshi_event=event)); continue
        result.append(dict(r,**extra,kalshi_event=event,ticker_a=p_a['ticker'],
                           ticker_b=p_b['ticker'],reason='Pending quote'))
    return result

lock=threading.Lock()
last_request=0.
def candles(ticker,cutoff):
    global last_request
    directory=RAW/'candles'
    directory.mkdir(exist_ok=True)
    fn=directory/f'{ticker}-{cutoff}.json'
    if fn.exists(): return json.loads(fn.read_text())
    with lock:
        time.sleep(max(0,.125-(time.monotonic()-last_request)))
        last_request=time.monotonic()
    data=get(API+f'/historical/markets/{ticker}/candlesticks',
             {'start_ts':cutoff-1800,'end_ts':cutoff,'period_interval':1})['candlesticks']
    fn.write_text(json.dumps(data,separators=(',',':')))
    return data

def best_quotes(candles_a,candles_b,cutoff):
    sides=[]
    for series in (candles_a,candles_b):
        side={}
        for c in series:
            t=int(c['end_period_ts'])
            if not cutoff-1800<t<=cutoff: continue
            try:
                b=float(c['yes_bid'].get('close', c['yes_bid'].get('close_dollars')))
                a=float(c['yes_ask'].get('close', c['yes_ask'].get('close_dollars')))
                if 0<b<=a<1: side[t]=b,a
            except (ValueError,TypeError,KeyError):
                continue
        sides.append(side)
    ts=set(sides[0]) & set(sides[1])
    if not ts: return None
    t=max(ts)
    return t,*sides[0][t],*sides[1][t]

def enrich(r):
    if r['reason']!='Pending quote': return r
    cutoff=int(datetime.fromisoformat(r['cutoff_utc']).timestamp())
    try:
        a,b=(candles(r[k],cutoff) for k in ('ticker_a','ticker_b'))
    except (RuntimeError,httpx.HTTPError) as exc:
        print('Quote fetch failed',r['kalshi_event'],str(exc),flush=True)
        return dict(r,reason='Quote endpoint unavailable')
    q=best_quotes(a,b,cutoff)
    if q is None: return dict(r,reason='No synchronized two-sided pre-card quote')
    t,ba,aa,bb,ab=q
    mid_a=(ba+aa)/2
    mid_b=(bb+ab)/2
    return dict(r,reason='Scored',quote_utc=datetime.fromtimestamp(t,timezone.utc).isoformat(),
                 bid_a=ba,ask_a=aa,bid_b=bb,ask_b=ab,market_p_a=mid_a/(mid_a+mid_b))

if __name__=='__main__':
    import sys
    rs=joined(load_study())
    save('kalshi_join.json',rs)
    print(Counter(r['reason'] for r in rs),flush=True)
    if '--join-only' in sys.argv: raise SystemExit
    with ThreadPoolExecutor(max_workers=5) as pool:
        output=[]
        for j,r in enumerate(pool.map(enrich,rs),1):
            output.append(r)
            if j%50==0: print(j,Counter(r['reason'] for r in output),flush=True)
    save('kalshi_quotes.json',output)
    print(Counter(r['reason'] for r in output))
