"""Bounded chronological XGBoost search with independently tuned feature families."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

CUTOFF = "2026-04-25"
FINAL = "2026-04-26"
STANDALONE_SEARCH = tuple(
    f"{year}-{month}-01" for year in range(2022, 2025) for month in ("01", "07")
)
HISTORICAL_CHECK = ("2025-01-01", "2025-07-01", "2026-01-01")
MARKET_SEARCH = tuple(f"2025-{month:02d}-01" for month in range(8, 13))
MARKET_CHECK = ("2026-01-01",)
LEGACY = ("raw", "sigmoid", "shrink10", "temperature")
EXTRA = ("anchor_half",)
KINDS = ("fighter", "odds", "offset", "market_only", "pooled_odds", "pooled_offset")


@dataclass(frozen=True)
class Parameters:
    depth: int = 3
    trees: int = 300
    eta: float = 0.03
    child: float = 5
    rows: float = 0.85
    cols: float = 0.85
    l2: float = 4
    l1: float = 0
    gamma: float = 0
    early: bool = False
    quality: bool = False
    history: int = 0


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_arrays(path):
    with np.load(path, allow_pickle=False) as loaded:
        return dict(loaded)


def logits(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def score(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    assert len(y) == len(p) > 0 and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    t = np.clip(p, 1e-7, 1 - 1e-7)
    hit = (p >= 0.5) == y
    return dict(
        n=len(y),
        correct=int(hit.sum()),
        accuracy=float(hit.mean()),
        brier=float(np.mean((p - y) ** 2)),
        log_loss=float(np.mean(-y * np.log(t) - (1 - y) * np.log1p(-t))),
        auc=float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
    )


def group_columns(data, family):
    groups = {"base", "exp", "ctx", "rating"}
    if family != "base":
        groups.add("composites")
    if family == "interactions":
        groups.add("interactions")
    return [i for i, name in enumerate(data["columns"]) if name.split("_")[0] in groups]


def mirrored(p):
    return np.r_[p, 1 - p]


def tree_inputs(data, idx, cols, venue, kind, quality):
    x = data["x"][idx][:, :, cols]
    a, b = x.transpose(1, 0, 2)
    kwargs = {}
    if kind in {"odds", "offset", "market_only"}:
        market = data[venue][idx]
        if not np.isfinite(market).all():
            raise ValueError("Odds models require a verified quote for every row")
        margin = logits(market)
        additions = []
        if kind in {"odds", "market_only"}:
            additions.append(np.column_stack([margin, -margin]))
        if kind == "offset":
            kwargs["base_margin"] = np.r_[margin, -margin]
        if quality and venue == "kalshi":
            for key in ("spread", "age"):
                z = data[key][idx]
                additions.append(np.column_stack([z, z]))
        if kind == "market_only":
            a = b = np.empty((len(idx), 0))
        if additions:
            extra = np.stack(additions, axis=-1).transpose(1, 0, 2)
            a, b = np.c_[a, extra[0]], np.c_[b, extra[1]]
    return np.concatenate((a, b)), kwargs


def predict_tree(model, data, idx, cols, venue, kind, quality):
    x, kw = tree_inputs(data, idx, cols, venue, kind, quality)
    a, b = model.predict_proba(x, **kw)[:, 1].reshape(2, -1)
    return (a + 1 - b) / 2


def train_idx(data, origin, venue, params):
    days = data["days"]
    allowed = np.ones(len(days), dtype=bool) if not venue else np.isfinite(data[venue])
    eligible = np.flatnonzero((days < origin) & allowed)
    if venue:
        # Reserve the last fifth, with whole dates and at least roughly 12 bouts, for calibrating.
        if len(eligible) < 50:
            raise ValueError(f"Only {len(eligible)} {venue} rows before {origin}")
        edge = days[eligible[-max(12, len(eligible) // 5)]]
    else:
        edge = str(date.fromisoformat(origin) - timedelta(days=182))
    train = eligible[days[eligible] < edge]
    cal = eligible[days[eligible] >= edge]
    if params.history:
        start = str(date.fromisoformat(edge) - timedelta(days=365 * params.history))
        train = train[days[train] >= start]
    assert len(train) >= 30 and len(cal) >= 10, origin
    assert days[train[-1]] < days[cal[0]] <= days[cal[-1]] < origin <= FINAL
    return train, cal


def calibration(raw, y):
    sigmoid = (
        LogisticRegression(fit_intercept=False, C=10)
        .fit(logits(mirrored(raw)).reshape(-1, 1), mirrored(y))
        .coef_[0, 0]
    )
    z = logits(raw.astype(float))

    def objective(s):
        return np.mean(np.logaddexp(0, z * s) - y * z * s) + 0.02 * (s - 1) ** 2

    result = minimize_scalar(objective, bounds=(0.25, 3), method="bounded")
    assert result.success
    return {"sigmoid": float(sigmoid), "temperature": float(result.x)}


def apply_cal(method, scalars, raw, market=None):
    if method == "raw":
        return raw
    if method == "shrink10":
        return 0.5 + (raw.astype(float) - 0.5) * 0.9
    if method == "anchor_half":
        return expit((logits(raw.astype(float)) + logits(market)) / 2)
    values = raw if method == "sigmoid" else raw.astype(float)
    return expit(scalars[method] * logits(values))


def train_model(data, family, kind, venue, params, origin, seed):
    cols = group_columns(data, family)
    train, cal = train_idx(data, origin, venue, params)
    training_data = data
    if kind.startswith("pooled_"):
        assert venue == "kalshi"
        kind = kind.removeprefix("pooled_")
        # Each bout contributes once. Prefer timestamped Kalshi when both sources exist.
        combined = np.where(np.isfinite(data["kalshi"]), data["kalshi"], data["sportsbook"])
        training_data = data | {"kalshi": combined}
        train = np.flatnonzero(np.isfinite(combined) & (data["days"] < data["days"][cal[0]]))
    fitted = train
    kw = {}
    options = {}
    if params.early:
        stop_edge = data["days"][train[-max(12, len(train) // 6)]]
        fitted = train[data["days"][train] < stop_edge]
        stop = train[data["days"][train] >= stop_edge]
        assert len(fitted) >= 20 and len(stop) >= 8
        sx, margin = tree_inputs(training_data, stop, cols, venue, kind, params.quality)
        kw["eval_set"] = [(sx, mirrored(data["y"][stop]))]
        if margin:
            kw["base_margin_eval_set"] = [margin["base_margin"]]
        options = {"early_stopping_rounds": 35, "eval_metric": "logloss"}
    x, margin = tree_inputs(training_data, fitted, cols, venue, kind, params.quality)
    model = XGBClassifier(
        n_estimators=params.trees,
        max_depth=params.depth,
        learning_rate=params.eta,
        min_child_weight=params.child,
        subsample=params.rows,
        colsample_bytree=params.cols,
        reg_lambda=params.l2,
        reg_alpha=params.l1,
        gamma=params.gamma,
        n_jobs=2,
        tree_method="hist",
        random_state=seed,
        **options,
    )
    model.fit(
        x, mirrored(data["y"][fitted]), sample_weight=np.ones(len(x)), verbose=False, **kw, **margin
    )
    pc = predict_tree(model, data, cal, cols, venue, kind, params.quality)
    scalars = calibration(pc, data["y"][cal])
    return dict(
        model=model,
        cols=cols,
        params=asdict(params),
        kind=kind,
        venue=venue,
        family=family,
        scalars=scalars,
        fit_ids=data["ids"][fitted],
        cal_ids=data["ids"][cal],
    )


def bundle_predict(bundle, data, idx, method):
    kind, venue, params = (bundle[key] for key in ("kind", "venue", "params"))
    raw = predict_tree(bundle["model"], data, idx, bundle["cols"], venue, kind, params["quality"])
    return apply_cal(method, bundle["scalars"], raw, data[venue][idx] if venue else None)


def fold_index(data, start, end, venue=None):
    mask = (data["days"] >= start) & (data["days"] < end)
    if venue:
        mask &= np.isfinite(data[venue])
    return np.flatnonzero(mask)


def evaluate(data, family, kind, venue, params, origins, end, seed, methods):
    all_idx, by_method, folds = [], {m: [] for m in methods}, {}
    for start, stop in zip(origins, (*origins[1:], end), strict=True):
        idx = fold_index(data, start, stop, venue)
        if not len(idx):
            raise ValueError(f"Empty score fold {start}, {stop}, {venue}")
        bundle = train_model(data, family, kind, venue, params, start, seed)
        assert not np.intersect1d(
            data["ids"][idx], np.r_[bundle["fit_ids"], bundle["cal_ids"]]
        ).size
        folds[start] = {}
        all_idx.extend(idx)
        for method in methods:
            p = bundle_predict(bundle, data, idx, method)
            by_method[method].extend(p.tolist())
            folds[start][method] = score(data["y"][idx], p)
    return {
        "metrics": {m: score(data["y"][all_idx], p) for m, p in by_method.items()},
        "folds": folds,
        "indices": all_idx,
        "predictions": by_method,
    }


def candidates(rng, markets):
    base = Parameters()
    for params in (
        base,
        replace(base, depth=2, trees=250),
        replace(base, depth=1, trees=350),
        replace(base, depth=4, trees=250),
        replace(base, depth=2, trees=950, eta=0.015, early=True),
        replace(base, depth=3, trees=750, eta=0.015, early=True),
        replace(base, depth=2, trees=150, eta=0.05, child=9, l2=12),
        replace(base, depth=1, trees=100, eta=0.035, child=8, l2=12, rows=1, cols=1),
    ):
        yield params
    while True:
        eta = float(rng.choice([0.01, 0.015, 0.022, 0.03, 0.045, 0.065, 0.09]))
        trees = int(np.clip(round(rng.choice([3, 6, 9, 12, 18, 24]) * 0.035 / eta * 30), 50, 1200))
        yield Parameters(
            depth=int(rng.integers(1, 5 if markets else 6)),
            trees=trees,
            eta=eta,
            child=float(rng.choice([2, 4, 5, 8, 12, 18])),
            rows=float(rng.choice([0.65, 0.8, 0.85, 1.0])),
            cols=float(rng.choice([0.60, 0.75, 0.85, 1.0])),
            l2=float(rng.choice([1, 2, 4, 8, 16, 28])),
            l1=float(rng.choice([0, 0, 0.2, 0.8, 2])),
            gamma=float(rng.choice([0, 0, 0.1, 0.4])),
            early=bool(rng.choice([False, False, True])),
            quality=markets and bool(rng.integers(2)),
            history=0 if markets else int(rng.choice([0, 0, 0, 0, 6, 8])),
        )


def refine(rng, parent, markets):
    field = str(rng.choice(["depth", "trees", "eta", "child", "l2", "l1", "rows", "cols", "early"]))
    if field == "depth":
        value = int(np.clip(parent.depth + rng.choice([-1, 1]), 1, 4 if markets else 5))
    elif field == "trees":
        value = int(np.clip(round(parent.trees * rng.choice([0.55, 0.75, 1.3, 1.65])), 50, 1400))
    elif field == "eta":
        value = round(
            float(np.clip(parent.eta * rng.choice([0.65, 0.8, 1.25, 1.5]), 0.008, 0.12)), 4
        )
    elif field == "early":
        value = not parent.early
    elif field in {"rows", "cols"}:
        value = round(
            float(np.clip(getattr(parent, field) + rng.choice([-0.2, -0.1, 0.1, 0.2]), 0.5, 1)), 3
        )
    else:
        value = round(
            float(np.clip((getattr(parent, field) or 0.4) * rng.choice([0.5, 1.5, 2]), 0.05, 45)), 3
        )
    return replace(parent, **{field: value})


def rank(row):
    return row["best"]["log_loss"], row["best"]["brier"], -row["best"]["correct"]


def search(args):
    data = read_arrays(args.data)
    assert max(data["days"]) <= CUTOFF
    assert all(k in data for k in ("y", "x"))
    origins, end = (
        (MARKET_SEARCH, "2026-01-01") if args.venue else (STANDALONE_SEARCH, "2025-01-01")
    )
    # The matched-only fighter control is separate from UKAB trained on the full archive.
    methods = LEGACY + EXTRA if args.kind != "fighter" else LEGACY
    rng = np.random.default_rng(args.search_seed)
    proposals = candidates(rng, bool(args.venue))
    ledger, seen = [], set()
    with args.ledger.open("x") as log:
        for trial in range(args.trials):
            cfg = next(proposals)
            if trial >= args.trials * 0.60 and trial % 3:
                cfg = refine(
                    rng,
                    Parameters(**sorted(ledger, key=rank)[trial % 5]["params"]),
                    bool(args.venue),
                )
            while cfg in seen:
                cfg = next(proposals)
            seen.add(cfg)
            start = time.monotonic()
            out = evaluate(data, args.family, args.kind, args.venue, cfg, origins, end, 42, methods)
            winner = min(
                out["metrics"],
                key=lambda m: (out["metrics"][m]["log_loss"], out["metrics"][m]["brier"]),
            )
            entry = dict(
                trial=trial,
                params=asdict(cfg),
                method=winner,
                best=out["metrics"][winner],
                metrics=out["metrics"],
                folds=out["folds"],
                seconds=round(time.monotonic() - start, 3),
            )
            ledger.append(entry)
            log.write(json.dumps(entry, allow_nan=False) + "\n")
            log.flush()
            if trial % 5 == 0 or entry is min(ledger, key=rank):
                print(args.kind, args.family, args.venue, trial, winner, entry["best"], flush=True)

    finalists = []
    for row in sorted(ledger, key=rank)[: min(6, len(ledger))]:
        cfg, method = Parameters(**row["params"]), row["method"]
        checked = [
            evaluate(data, args.family, args.kind, args.venue, cfg, origins, end, seed, (method,))
            for seed in (149, 256)
        ]
        seed_loss = [c["metrics"][method]["log_loss"] for c in checked]
        seed_brier = [c["metrics"][method]["brier"] for c in checked]
        finalists.append(
            dict(
                **row,
                repeat_log_loss=seed_loss,
                repeat_brier=seed_brier,
                stable_loss=float(np.mean([row["best"]["log_loss"], *seed_loss])),
            )
        )
    selected = min(finalists, key=lambda t: (t["stable_loss"], t["best"]["brier"]))
    summary = dict(
        family=args.family,
        kind=args.kind,
        venue=args.venue,
        search_seed=args.search_seed,
        data_sha256=file_digest(args.data),
        trial_count=len(ledger),
        selected=selected,
        seed_checks=finalists,
        baseline=ledger[0],
    )
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        "selected",
        args.family,
        args.kind,
        args.venue,
        selected["params"],
        selected["method"],
        selected["stable_loss"],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--family", choices=["base", "composites", "interactions"], required=True)
    parser.add_argument("--kind", choices=KINDS, default="fighter")
    parser.add_argument("--venue", choices=["kalshi", "sportsbook"])
    parser.add_argument("--trials", type=int, default=48)
    parser.add_argument("--search-seed", type=int, default=622)
    args = parser.parse_args()
    if args.trials < 8 or (args.kind != "fighter" and not args.venue):
        parser.error("Choose at least eight trials and specify the venue for odds-based models")
    search(args)


if __name__ == "__main__":
    main()
