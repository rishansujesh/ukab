"""Build a separate bookmaker-price benchmark from the Best Fight Odds archive."""
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import gzip
import re
from statistics import median
from urllib.parse import urlparse
from xml.etree import ElementTree
import threading
import time
import httpx
from bs4 import BeautifulSoup
from collect import RAW,save
from match_quotes import load_study,norm as shared_norm

# Additional spelling and full-name matches observed on the same archived card
# against the same opponent. Ambiguous duplicate price records are left unmatched.
BOOK_ALIASES={
    'marcotuliosilva':'marcotulio','zacharyreese':'zachreese',
    'asualmabaev':'asualmabayev','ramazonbektemirov':'ramazantemirov',
    'kauafernandes':'kauefernandes','robertvalentinfrey':'robertvalentin',
    'patriciofreire':'patriciopitbull','sumudaerjisumudaerji':'sumudaerji',
    'heilia lateng'.replace(' ',''):'alatengheili','alatengheilialateng':'alatengheili',
    'timothycuamba':'timmycuamba','patrickmix':'patchymix',
    'elizeuzaleski':'elizeuzaleskidosantos','romandolideze':'romandolidze',
    'baysangursusurkaev':'baisangursusurkaev','aljamainstirling':'aljamainsterling',
    'joepfyer':'joepyfer','patsabbatini':'patsabatini','allenfrye':'allenfryejr',
    'charlesjohson':'charlesjohnson','kimsangwook':'sangwookkim',
    'michaloleksiejczluk':'michaloleksiejczuk','josemedina':'josedanielmedina',
    'azamtbekoev':'azamatbekoev',
}
def norm(name):
    key=shared_norm(name)
    return BOOK_ALIASES.get(key,key)

def pair(a,b):
    return frozenset([norm(a),norm(b)])

BASE='https://www.bestfightodds.com'
client=httpx.Client(timeout=30,follow_redirects=True,
                    headers={'User-Agent':'UKAB historical odds research/1.0'})
REQUEST_LOCK=threading.Lock()
last_request=0.
def body(url):
    global last_request
    for attempt in range(4):
        with REQUEST_LOCK:
            time.sleep(max(0,.9-(time.monotonic()-last_request)))
            last_request=time.monotonic()
        try:
            r=client.get(url)
            if r.status_code in (429,500,502,503,504):
                time.sleep(2**attempt)
                continue
            r.raise_for_status()
            return r.content
        except httpx.TransportError:
            if attempt==3: raise
    raise RuntimeError(url)

def archive_pages(dates):
    p=RAW/'bfo_sitemap.xml'
    if not p.exists(): p.write_bytes(body(BASE+'/sitemap-events.xml'))
    root=ElementTree.fromstring(p.read_bytes())
    paths={}
    for item in root:
        url,dt=(x.text for x in list(item)[:2])
        if not re.search(r'/events/ufc(?:-|$)',url or ''): continue
        d=date.fromisoformat(dt)
        if any(abs((t-d).days)<=1 for t in dates):
            paths[url]=d
    return paths

def parse_odds(s):
    m=re.match(r'^([+−–-]\s*\d+)(?:\s|$)',s)
    if not m: return None
    v=int(re.sub(r'\s','',m[1]).replace('−','-').replace('–','-'))
    return v if 100<=abs(v)<=10000 else None

def implied(american):
    return 100/(100+american) if american>0 else -american/(100-american)

def parse(url,dt):
    p=RAW/'bfo'
    p.mkdir(exist_ok=True)
    file=p/(urlparse(url).path.split('/')[-1]+'.html.gz')
    if not file.exists(): file.write_bytes(gzip.compress(body(url)))
    soup=BeautifulSoup(gzip.decompress(file.read_bytes()),'html.parser')
    found=[]
    for t in soup.select('table.odds-table:not(.odds-table-responsive-header)'):
        trs=t.select('tr')
        if not trs: continue
        heads=trs[0].find_all('th',recursive=False)
        books={i:h for i,c in enumerate(heads) if (a:=c.find('a')) and                (h:=a.get_text(' ',strip=True)).lower() not in ('polymarket','kalshi','robinhood')}
        for j,tr in enumerate(trs[1:-1],1):
            first=tr.select_one('th[data-admin-matchup] a[href*="/fighters/"]')
            if first is None: continue
            second=trs[j+1].select_one('th a[href*="/fighters/"]')
            if second is None or trs[j+1].select_one('th[data-admin-matchup]'):continue
            cells=[r.find_all(['th','td'],recursive=False) for r in (tr,trs[j+1])]
            paired={}
            for i,book in books.items():
                if i>=min(map(len,cells)): continue
                a,b=(parse_odds(c[i].get_text(' ',strip=True)) for c in cells)
                if a is None or b is None: continue
                pa,pb=implied(a),implied(b)
                if .98<=pa+pb<=1.25:
                    paired[book]=[a,b,pa/(pa+pb)]
            if paired:
                found.append(dict(a=first.get_text(' ',strip=True),b=second.get_text(' ',strip=True),
                                  day=str(dt),url=url,paired=paired))
    return found

def main():
    targets=load_study()
    if (RAW/'sportsbook_source_pairs.json').exists():
        import json
        archive=json.loads((RAW/'sportsbook_source_pairs.json').read_text())
    else:
        archive=collect_archive(targets)
    return match_archive(targets,archive)

def collect_archive(targets):
    paths=archive_pages({date.fromisoformat(t['day']) for t in targets})
    print('Archived event pages',len(paths),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        archive=[]
        for i,rs in enumerate(pool.map(lambda x:parse(*x),paths.items()),1):
            archive.extend(rs)
            if i%10==0: print('BFO cards fetched',i,flush=True)
    save('sportsbook_source_pairs.json',archive)
    return archive

def match_archive(targets,archive):
    lookup=defaultdict(list)
    for r in archive: lookup[pair(r['a'],r['b'])].append(r)
    output=[]
    for t in targets:
        d=date.fromisoformat(t['day'])
        rows=[r for r in lookup[pair(t['a'],t['b'])] if abs((d-date.fromisoformat(r['day'])).days)<=1]
        if len(rows)>1:
            same_date=[r for r in rows if r['day']==t['day']]
            if same_date: rows=same_date
        if len(rows)!=1:
            output.append(dict(t,reason='No unique paired sportsbook line'))
            continue
        rec=rows[0]
        aligned=norm(rec['a'])==norm(t['a'])
        books={k: v if aligned else [v[1],v[0],1-v[2]] for k,v in rec['paired'].items()}
        output.append(dict(t,reason='Scored',url=rec['url'],book_count=len(books),books=books,
                           market_p_a=median(v[2] for v in books.values())))
    save('sportsbook_quotes.json',output)
    print(Counter(r['reason'] for r in output),flush=True)
if __name__=='__main__':main()
