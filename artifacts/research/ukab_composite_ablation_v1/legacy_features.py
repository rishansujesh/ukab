"""Replay the original Phase 3 heuristics over the challenger's outcome history."""

from collections import defaultdict
from datetime import timedelta
from itertools import groupby

from features import CUTOFF

from ukab.app.services.phase3_snapshots import _bout_duration_minutes
from ukab.app.services.phase3_training_features import _diff, _reach_stance_interaction

STATS = (
    "sig_str_landed",
    "sig_str_attempted",
    "kd",
    "td_landed",
    "td_attempted",
    "sub_attempts",
)


def fighter_fields(minutes, own, opponent):
    """Match the legacy snapshot formula and rounding exactly."""
    landed, attempted, kd, td, td_attempted, sub = own
    absorbed, thrown, kd_against, td_against, td_faced, _ = opponent

    def rate(count, multiple=1):
        return count * multiple / minutes if minutes else 0.0

    def pct(a, b):
        return a / b * 100 if b else 0.0

    striking = rate(landed)
    striking_defense = pct(thrown - absorbed, thrown)
    takedowns = rate(td, 15)
    takedown_defense = pct(td_faced - td_against, td_faced)
    scores = {
        "striking_composite_v1": striking
        - rate(absorbed)
        + 0.5 * pct(landed, attempted)
        + 0.5 * striking_defense
        + rate(kd, 15)
        - rate(kd_against, 15),
        "offensive_grappling_composite_v1": takedowns + 0.5 * pct(td, td_attempted) + rate(sub, 15),
        "defensive_grappling_composite_v1": takedown_defense - rate(td_against, 15),
        "sig_str_landed_per_min": striking,
        "sig_str_defense_proxy_pct": striking_defense,
        "td_landed_per_15": takedowns,
        "td_defense_proxy_pct": takedown_defense,
    }
    return {k: round(v, 6) for k, v in scores.items()}


def matchup_fields(a, b):
    return {
        **{
            f"composites_{key}_diff": _diff(a[key], b[key])
            for key in (
                "striking_composite_v1",
                "offensive_grappling_composite_v1",
                "defensive_grappling_composite_v1",
            )
        },
        "interactions_a_td_offense_x_b_td_defense": round(
            a["td_landed_per_15"] * b["td_defense_proxy_pct"], 6
        ),
        "interactions_b_td_offense_x_a_td_defense": round(
            b["td_landed_per_15"] * a["td_defense_proxy_pct"], 6
        ),
        "interactions_a_striking_x_b_striking_defense": round(
            a["sig_str_landed_per_min"] * b["sig_str_defense_proxy_pct"], 6
        ),
        "interactions_b_striking_x_a_striking_defense": round(
            b["sig_str_landed_per_min"] * a["sig_str_defense_proxy_pct"], 6
        ),
        "interactions_reach_diff_x_stance_open_flag": _reach_stance_interaction(a, b),
    }


def legacy_features(history, targets, freeze=None):
    """Generate original inputs in orientation order, with no target outcomes."""
    fights, totals, _, bios = history
    raw = {(s["bout_id"], s["fighter_id"]): [s[k] or 0 for k in STATS] for s in totals}
    profiles = {b["id"]: b for b in bios}
    minutes = defaultdict(float)
    available = set()
    own = defaultdict(lambda: [0] * len(STATS))
    opp = defaultdict(lambda: [0] * len(STATS))
    pending = iter(fights)
    next_bout = next(pending, None)
    output = {}

    def profile(fid):
        vals = fighter_fields(minutes[fid], own[fid], opp[fid])
        bio = profiles.get(fid, {}) if fid in available else {}
        return {**vals, "reach_cm": bio.get("reach_cm"), "stance": bio.get("stance")}

    for day, group in groupby(targets, key=lambda row: row["day"]):
        asof = day - timedelta(days=1)
        if freeze is not None:
            asof = min(freeze, asof)
        if asof > CUTOFF:
            raise ValueError("Heuristic histories must stop at the development cutoff")
        while next_bout is not None and next_bout["day"] <= asof:
            bout = next_bout
            elapsed = _bout_duration_minutes(bout["rounds"], bout["seconds"])
            for x, y in (("a", "b"), ("b", "a")):
                fid, oid = bout[x], bout[y]
                minutes[fid] += elapsed
                available.add(fid)
                vs = raw.get((bout["id"], fid), [0] * len(STATS))
                against = raw.get((bout["id"], oid), [0] * len(STATS))
                for j, (v, o) in enumerate(zip(vs, against, strict=True)):
                    own[fid][j] += v
                    opp[fid][j] += o
            next_bout = next(pending, None)
        for t in group:
            a, b = profile(t["a"]), profile(t["b"])
            output[t["id"]] = matchup_fields(a, b), matchup_fields(b, a)

    return output


def augment(history, targets, cases, freeze=None):
    groups = legacy_features(history, targets, freeze=freeze)
    if set(groups) != {row[0] for row in cases}:
        raise ValueError("Mismatch between challenger and legacy matchup identifiers")
    return [(i, day, a | groups[i][0], b | groups[i][1], elo) for i, day, a, b, elo in cases]
