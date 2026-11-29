"""Fetch public historical benchmark inputs without user credentials."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

HERE=Path(__file__).resolve().parent
RAW=HERE/'source'
RAW.mkdir(exist_ok=True)
API='https://external-api.kalshi.com/trade-api/v2'
ESPN='https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard'
client=httpx.Client(timeout=25,follow_redirects=True)

def get(url,params=None):
    for attempt in range(5):
        try:
            r=client.get(url,params=params)
            if r.status_code in (429,500,502,503,504):
                time.sleep(min(20, max(float(r.headers.get('retry-after','0') or 0), .8*2**attempt)))
                continue
            r.raise_for_status()
            return r.json()
        except httpx.TransportError:
            if attempt==4: raise
            time.sleep(.8*2**attempt)
    raise RuntimeError(f'Public endpoint repeatedly unavailable: {url}')

def save(file,data):
    (RAW/file).write_text(json.dumps(data,separators=(',',':')))

def pages(path,base,key,stop=None):
    out=[]
    cursor=None
    visited=set()
    for n in range(25):
        d=get(API+path,{**base,**({'cursor':cursor} if cursor else {})})
        rows=d[key]
        out.extend(rows)
        cursor=d.get('cursor')
        print(path,n+1,len(rows),flush=True)
        if not cursor or not rows or (stop and stop(rows)): return out
        if cursor in visited: raise ValueError('Repeated pagination cursor')
        visited.add(cursor)
    raise ValueError('Unexpected pagination length')

def main():
    cut=get(API+'/historical/cutoff')
    save('kalshi_cutoff.json',cut)
    start=datetime(2025,1,1,tzinfo=timezone.utc)
    end=datetime(2026,4,28,tzinfo=timezone.utc)
    criteria={'series_ticker':'KXUFCFIGHT','limit':500,
              'min_close_ts':int(start.timestamp()),'max_close_ts':int(end.timestamp())}
    markets=pages('/historical/markets',criteria,'markets')
    save('kalshi_markets.json',markets)
    print('markets',len(markets),min(x['close_time'] for x in markets),max(x['close_time'] for x in markets))
    events=[]
    for start,end in [('20250101','20250331'),('20250401','20250630'),('20250701','20250930'),
                      ('20251001','20251231'),('20260101','20260331'),('20260401','20260427')]:
        chunk=get(ESPN,{'dates':start+'-'+end,'limit':100})['events']
        events.extend(chunk)
        print('ESPN',start,len(chunk),flush=True)
    save('espn_events.json',events)

if __name__=='__main__': main()
