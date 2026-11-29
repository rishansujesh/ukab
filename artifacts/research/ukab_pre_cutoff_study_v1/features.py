"""Read-only UKAB exports and event-ordered pre-fight features."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import math
import re

import numpy as np
from sqlalchemy import text
from ukab.app.core.sa_db import get_engine

CUTOFF = date(2026, 4, 25)
START = date(2013, 1, 1)
END = date(2026, 11, 21)
STAT_FIELDS = ('kd', 'sig_str_landed', 'sig_str_attempted', 'td_landed',
               'td_attempted', 'sub_attempts', 'ctrl_seconds')
DIVISIONS = ('flyweight', 'bantamweight', 'featherweight', 'lightweight', 'welterweight',
             'middleweight', 'light heavyweight', 'heavyweight')

def division(value):
    label = (value or '').lower()
    return next((d for d in sorted(DIVISIONS, key=len, reverse=True) if label.endswith(d)),
                'other')

def duration(round_number, ending_seconds, time_format):
    """Use listed round lengths where available, including historical formats."""
    lengths = re.search(r'\(([\d-]+)\)', time_format or '')
    minutes = [int(n) for n in lengths.group(1).split('-')] if lengths else []
    elapsed = sum(minutes[i] if i < len(minutes) else 5 for i in range(round_number - 1))
    return elapsed + ending_seconds / 60

def rows(conn, sql, **params):
    return [dict(r) for r in conn.execute(text(sql), params).mappings()]

def read_history():
    with get_engine().connect() as c:
        c.execute(text('SET TRANSACTION READ ONLY'))
        fights = rows(c, """
          SELECT b.id, e.event_date AS day, b.fighter_a_id AS a, b.fighter_b_id AS b,
                 b.winner_fighter_id AS winner, b.round_ended AS rounds,
                 b.time_ended_seconds AS seconds, b.time_format, b.weight_class,
                 b.is_title_fight AS title
          FROM bouts b JOIN events e ON e.id=b.event_id
          WHERE e.event_date <= :cutoff AND b.round_ended >= 1
             AND b.time_ended_seconds >= 0
          ORDER BY e.event_date, b.id
        """, cutoff=CUTOFF)
        totals = rows(c, """
          SELECT s.bout_id, s.fighter_id, s.kd, s.sig_str_landed, s.sig_str_attempted,
                 s.td_landed, s.td_attempted, s.sub_attempts, s.ctrl_seconds
          FROM fight_stats_totals s JOIN bouts b ON b.id=s.bout_id
          JOIN events e ON e.id=b.event_id WHERE e.event_date <= :cutoff
          ORDER BY s.bout_id, s.fighter_id
        """, cutoff=CUTOFF)
        rounds = rows(c, """
          SELECT s.bout_id, s.fighter_id, s.round_num, s.sig_str_landed
          FROM fight_stats_round s JOIN bouts b ON b.id=s.bout_id
          JOIN events e ON e.id=b.event_id WHERE e.event_date <= :cutoff
            AND s.round_num IN (1,3) ORDER BY s.bout_id, s.fighter_id, s.round_num
        """, cutoff=CUTOFF)
        bios = rows(c, """
          SELECT DISTINCT f.id, f.full_name, f.dob, f.height_cm, f.reach_cm, f.stance
          FROM fighters f JOIN bouts b ON f.id IN (b.fighter_a_id,b.fighter_b_id)
          JOIN events e ON e.id=b.event_id WHERE e.event_date <= :cutoff
          ORDER BY f.id
        """, cutoff=CUTOFF)
    assert max(r['day'] for r in fights) <= CUTOFF
    return fights, totals, rounds, bios

def read_external(expected_ids):
    """Matchup metadata only; outcomes are loaded separately after predictions."""
    with get_engine().connect() as c:
        c.execute(text('SET TRANSACTION READ ONLY'))
        matchups = rows(c, """
          SELECT b.id, e.event_date AS day, b.fighter_a_id AS a, b.fighter_b_id AS b,
                 b.weight_class, b.is_title_fight AS title,
                 fa.full_name AS name_a, fb.full_name AS name_b
          FROM bouts b JOIN events e ON e.id=b.event_id
          JOIN fighters fa ON fa.id=b.fighter_a_id JOIN fighters fb ON fb.id=b.fighter_b_id
          WHERE b.id=ANY(:ids) AND e.event_date > :cutoff AND e.event_date <= :end
          ORDER BY e.event_date,b.id
        """, ids=sorted(expected_ids), cutoff=CUTOFF, end=END)
    assert {m['id'] for m in matchups} == expected_ids
    return matchups

def neutral_targets(targets,bios):
    names = {f['id']:f['full_name'] for f in bios}
    clean = []
    for row in targets:
        r = dict(row)
        a_name = r.get('name_a',names.get(r['a'],''))
        b_name = r.get('name_b',names.get(r['b'],''))
        if not a_name or not b_name:
            raise ValueError(f"Missing participant name for {r['id']}")
        order = lambda name, fid: (' '.join(name.casefold().split()),fid)
        if order(a_name,r['a']) > order(b_name,r['b']):
            r.update(a=r['b'],b=r['a'],name_a=b_name,name_b=a_name)
        else:
            r.update(name_a=a_name,name_b=b_name)
        clean.append(r)
    return clean

def read_labels(expected_ids):
    with get_engine().connect() as c:
        c.execute(text('SET TRANSACTION READ ONLY'))
        labels = rows(c, """
          SELECT id,winner_fighter_id AS winner FROM bouts WHERE id=ANY(:ids)
          ORDER BY id
        """, ids=sorted(expected_ids))
    assert {r['id'] for r in labels} == expected_ids
    return {r['id']: r['winner'] for r in labels}

@dataclass
class FighterFight:
    day: date
    outcome: float
    opponent_elo: float
    minutes: float
    own: dict
    opp: dict
    r1: tuple | None
    r3: tuple | None
    title: bool
    division: str
    striking_residual: float
    absorbing_residual: float

class History:
    def __init__(self, totals, rounds, bios):
        self.totals = {(s['bout_id'],s['fighter_id']): s for s in totals}
        self.rounds = {(s['bout_id'],s['fighter_id'],s['round_num']): s['sig_str_landed']
                       for s in rounds}
        self.bios = {r['id']: r for r in bios}
        self.records = defaultdict(list)
        self.elo = defaultdict(lambda: 1500.)
        self.division_elo = defaultdict(lambda: 1500.)
        self.last = None

    def update_card(self, fights):
        day = fights[0]['day']
        assert day <= CUTOFF and (self.last is None or self.last < day)
        assert all(f['day'] == day for f in fights)
        deltas = defaultdict(float)
        div_deltas = defaultdict(float)
        additions = []
        for f in fights:
            a, b = f['a'], f['b']
            if a == b:
                raise ValueError(f"Colliding participants on bout {f['id']}")
            d = division(f['weight_class'])
            pa = self.elo[a]
            pb = self.elo[b]
            winner = f['winner']
            # Ignore no-contests in rating updates. Draws are explicit in UFCStats.
            x = float(winner == a) if winner in (a,b) else .5
            if winner in (a,b):
                delta = 32*(x-elo_chance(pa-pb))
                deltas[a] += delta
                deltas[b] -= delta
                delta_d = 32*(x-elo_chance(self.division_elo[a,d]-self.division_elo[b,d]))
                div_deltas[a,d] += delta_d
                div_deltas[b,d] -= delta_d
            mins = duration(f['rounds'], f['seconds'], f['time_format'])
            for fid, oid, result, opponent in [(a,b,x,pb),(b,a,1-x,pa)]:
                own = self.totals.get((f['id'],fid),{})
                other = self.totals.get((f['id'],oid),{})
                opponent_rates = summarize_rates(self.records.get(oid,[]), prior=None)
                own_landed = own.get('sig_str_landed')
                opp_landed = other.get('sig_str_landed')
                reliable = len(self.records.get(oid,[])) >= 3 and mins >= 1
                striking_residual = own_landed/mins-opponent_rates['absorbed'] if reliable and own_landed is not None else np.nan
                absorbing_residual = opp_landed/mins-opponent_rates['striking'] if reliable and opp_landed is not None else np.nan
                rr = []
                for n in (1,3):
                    landed = self.rounds.get((f['id'],fid,n))
                    elapsed = (duration(n+1,0,f['time_format']) -
                               duration(n,0,f['time_format'])) if n < f['rounds'] else f['seconds']/60
                    rr.append((landed,elapsed) if landed is not None and elapsed > 0 else None)
                additions.append((fid, FighterFight(
                    day,result,opponent,mins,own,other,*rr,f['title'],d,striking_residual,absorbing_residual)))
        for fid, amount in deltas.items(): self.elo[fid] += amount
        for key, amount in div_deltas.items(): self.division_elo[key] += amount
        for fid, record in additions: self.records[fid].append(record)
        self.last = day

    def summarize(self, fid, day, d):
        history = self.records.get(fid, [])
        assert all(row.day < day for row in history)
        # Pre-cutoff bout evidence is required before using non-versioned bios.
        bio = self.bios.get(fid,{}) if history else {}
        days = (day-history[-1].day).days if history else np.nan
        age = (day-bio['dob']).days/365.25 if bio.get('dob') else np.nan
        minutes = sum(r.minutes for r in history)
        original = {
            'age':age,'height':bio.get('height_cm') or np.nan,
            'reach':bio.get('reach_cm') or np.nan,'rest':np.log1p(days),
            'experience':np.log1p(len(history)),'minutes':np.log1p(minutes),
            'titles':sum(r.title for r in history),
        }
        for y in (1.,0.):
            streak = 0
            for r in reversed(history):
                if r.outcome != y: break
                streak += 1
            original['win_streak' if y else 'loss_streak'] = streak
        linear = {
            'debut':float(not history), 'low_sample':float(len(history)<3 or minutes<30),
        }
        # Explicit NaN for missing evidence. Prior is fixed, shared across eras,
        # and derived solely from fights ending before modeling begins.
        career = summarize_rates(history, prior=None)
        prior = self.division_priors.get(d,self.prior)
        shrunk = summarize_rates(history, prior=prior)
        recent_weights = [2**(-(day-r.day).days/730) for r in history]
        recent = summarize_rates(history, prior=prior, weights=recent_weights)
        sr = dict(original)
        sr.update(career)
        rr = {f'recent_{k}':v for k,v in recent.items()}
        rr['recent_experience'] = np.log1p(sum(recent_weights))
        residuals = {}
        for key in ('striking_residual','absorbing_residual'):
            available = [(getattr(r,key), min(r.minutes,15.)) for r in history
                         if np.isfinite(getattr(r,key))]
            residuals[key] = sum(v*w for v,w in available)/(20+sum(w for _,w in available))
        adj = {**residuals,
            'elo':self.elo.get(fid,1500.), 'division_elo':self.division_elo.get((fid,d),1500.),
            'opponent_strength':math.fsum(r.opponent_elo for r in history)/len(history)
                                if history else np.nan,
            'opponent_adjusted_win_rate':
              (sum(r.outcome-elo_chance(1500-r.opponent_elo) for r in history))/(len(history)+5),
        }
        return sr, linear, shrunk, rr, adj, bio.get('stance')

    def matchup(self, f):
        day = f['day']
        assert self.last is None or self.last < day
        d = division(f['weight_class'])
        pa, ea, sa, ra, aa, stance_a = self.summarize(f['a'],day,d)
        pb, eb, sb, rb, ab, stance_b = self.summarize(f['b'],day,d)
        ctx = {f'weight_{w}':float(w==d) for w in (*DIVISIONS,'other')}
        ctx['title'] = float(bool(f['title']))
        ctx['open_stance'] = float(stance_a!=stance_b) if stance_a and stance_b else np.nan
        def oriented(a,b,ea,eb,sa,sb,ra,rb,aa,ab):
            margin = {f'base_{k}':a[k]-b[k] for k in a}
            margin.update({f'exp_{k}_{side}':v for side,x in (('a',ea),('b',eb)) for k,v in x.items()})
            margin.update({f'ctx_{k}':v for k,v in ctx.items()})
            margin |= {f'shr_{k}':sa[k]-sb[k] for k in sa}
            margin |= {f'form_{k}':ra[k]-rb[k] for k in ra}
            margin |= {f'rating_{k}':aa[k]-ab[k] for k in aa}
            return margin
        return (oriented(pa,pb,ea,eb,sa,sb,ra,rb,aa,ab),
                oriented(pb,pa,eb,ea,sb,sa,rb,ra,ab,aa),
                elo_chance(aa['elo']-ab['elo']))

def elo_chance(diff):
    return 1/(1+10**(-diff/400))

def summarize_rates(history, prior, weights=None):
    weights = weights if weights is not None else [1.]*len(history)
    def sums(side, keys):
        t = n = 0.
        for w,r in zip(weights,history,strict=True):
            stats = getattr(r,side)
            if r.minutes > 0 and all(stats.get(k) is not None for k in keys):
                t += w*stats[keys[0]]
                n += w*(stats[keys[1]] if len(keys)>1 else r.minutes)
        return t,n
    funcs = {
        'striking':('own',('sig_str_landed',),12),
        'absorbed':('opp',('sig_str_landed',),12),
        'accuracy':('own',('sig_str_landed','sig_str_attempted'),40),
        'defense':('opp',('sig_str_landed','sig_str_attempted'),40),
        'knockdown':('own',('kd',),18),
        'knocked_down':('opp',('kd',),18),
        'takedown':('own',('td_landed',),18),
        'td_accuracy':('own',('td_landed','td_attempted'),8),
        'td_defense':('opp',('td_landed','td_attempted'),8),
        'submissions':('own',('sub_attempts',),18),
        'control':('own',('ctrl_seconds',),18),
        'control_against':('opp',('ctrl_seconds',),18),
    }
    result = {}
    for k,(side,keys,strength) in funcs.items():
        t,n = sums(side,keys)
        if prior is not None:
            t += strength*prior[k]
            n += strength
        result[k] = t/n if n else np.nan
    for key in ('r1','r3'):
        observed = [(w,*getattr(r,key)) for w,r in zip(weights,history,strict=True) if getattr(r,key) is not None]
        t = sum(w*s for w,s,_ in observed)
        n = sum(w*m for w,_,m in observed)
        if prior is not None:
            t += 8*prior[key]
            n += 8
        result[key] = t/n if n else np.nan
    return result

def by_day(fights):
    from itertools import groupby
    return groupby(fights, key=lambda f:f['day'])

def produce(history, totals, rounds, bios, targets, freeze=None, prior_end=date(2012,12,31)):
    """Generate target features before updating each date, with optional history cap."""
    from itertools import chain
    hist = History(totals,rounds,bios)
    events = iter(by_day(history))
    event = next(events,None)
    if event is None:
        raise ValueError('No historical events')
    while event and event[0] <= prior_end:
        hist.update_card(list(event[1]))
        event = next(events,None)
    # Pool a fixed long-run prior per statistic. It comes entirely from the pre-2013 history.
    observed = list(chain.from_iterable(hist.records.values()))
    hist.prior = summarize_rates(observed,prior=None)
    hist.prior = {k: v if np.isfinite(v) else 0. for k,v in hist.prior.items()}
    hist.division_priors = {}
    for d in DIVISIONS:
        div_prior = summarize_rates([r for r in observed if r.division == d],prior=None)
        hist.division_priors[d] = {k: .75*v+.25*hist.prior[k] if np.isfinite(v) else hist.prior[k]
                                  for k,v in div_prior.items()}
    data = []
    for day, group in by_day(targets):
        asof = min(day-timedelta(days=1),freeze) if freeze else day-timedelta(days=1)
        assert asof <= CUTOFF
        while event and event[0] <= asof:
            hist.update_card(list(event[1]))
            event = next(events,None)
        for f in group:
            x, reverse, elo = hist.matchup(f)
            data.append((f['id'],day,x,reverse,elo))
    return data
