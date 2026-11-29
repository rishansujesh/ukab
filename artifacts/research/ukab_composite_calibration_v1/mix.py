"""Evaluate market mixes using the archived event-ordered composite forecasts."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
from calibrate import HERE, load_csv, verify, write_csv, write_json

PREVIOUS_BLEND = HERE.parent / "ukab_market_blend_study_v1" / "study.py"
spec = importlib.util.spec_from_file_location("market_study", PREVIOUS_BLEND)
market = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = market
spec.loader.exec_module(market)
NAMED = (
    "linear_10",
    "linear_25",
    "linear_50",
    "logit_10",
    "logit_25",
    "logit_50",
    "fitted_logit",
    "gated_residual",
)
CONTROL = ("market_raw", "market_slope")
OLDER = "old_challenger_linear_25"


def rows(venue, chosen):
    roll = {int(r["bout_id"]): r for r in load_csv(HERE / "confirm_rolling.csv")}
    base = market.read_data(venue)
    for r in base:
        current = roll[r["id"]]
        assert r["day"] == current["day"] and r["winner_a"] == int(current["y"])
        r["old_model"] = r["model"]
        r["sigmoid"] = float(current["sigmoid"])
        r["selected_cal"] = float(current[chosen])
    return base


def inputs(name, rs):
    if name == OLDER:
        return "linear_25", rs
    tag, sep, method = name.partition(":")
    if not sep:
        return name, rs
    return method, [dict(r, model=r[tag]) for r in rs]


def fit(name, rs):
    method, use = inputs(name, rs)
    return market.fit(method, use)


def predict(name, weights, rs):
    method, use = inputs(name, rs)
    return market.forecast(method, weights, use)


def select():
    lock = verify()
    if (HERE / "market_lock.json").exists():
        raise FileExistsError("Market selection already recorded")
    chosen = lock["chosen"]["log_loss"]
    qualifiers = ("sigmoid", "selected_cal") if chosen != "sigmoid" else ("sigmoid",)
    candidates = tuple(f"{lab}:{method}" for lab in qualifiers for method in NAMED)
    result = {}
    for venue in market.VENUES:
        dev = [r for r in rows(venue, chosen) if r["day"] < "2026"]
        months = sorted({r["day"][:7] for r in dev if r["day"][:7] >= "2025-08"})
        model_scores = {}
        for n in (*CONTROL, *candidates, OLDER):
            p, y = [], []
            for month in months:
                train = [r for r in dev if r["day"][:7] < month]
                test = [r for r in dev if r["day"][:7] == month]
                assert max(r["day"] for r in train) < min(r["day"] for r in test)
                p.extend(predict(n, fit(n, train), test))
                y.extend(r["winner_a"] for r in test)
            model_scores[n] = {**market.score(np.array(y), np.array(p)), "weights": fit(n, dev)}
        winner = min(candidates, key=lambda m: model_scores[m]["log_loss"])
        benchmark = min(CONTROL, key=lambda m: model_scores[m]["log_loss"])
        result[venue] = {
            "training_n": len(dev),
            "last_training_date": max(r["day"] for r in dev),
            "benchmark": benchmark,
            "winner": winner,
            "validation": model_scores,
        }
    write_json(HERE / "market_lock.json", {"calibration": chosen, "venues": result})
    print("Locked market picks", {k: v["winner"] for k, v in result.items()}, flush=True)


def evaluate():
    verify()
    if (HERE / "market_metrics.json").exists():
        raise FileExistsError("Market check already recorded")
    import json

    lock = json.loads((HERE / "market_lock.json").read_text())
    outcome, output_rows = {}, []
    for venue, data in lock["venues"].items():
        population = rows(venue, lock["calibration"])
        later = [r for r in population if r["day"] >= "2026"]
        assert data["last_training_date"] < min(r["day"] for r in later)
        y = np.array([r["winner_a"] for r in later])
        forecasts = {k: predict(k, v["weights"], later) for k, v in data["validation"].items()}
        dates = [r["day"] for r in later]
        checks = tuple(
            dict.fromkeys(
                (
                    data["winner"],
                    "sigmoid:linear_25",
                    "selected_cal:linear_25",
                    "sigmoid:linear_10",
                    "selected_cal:linear_10",
                    OLDER,
                )
            )
        )
        checks = [k for k in checks if k in forecasts]
        baseline = forecasts["market_raw"]
        control = forecasts[data["benchmark"]]
        earlier = [r for r in population if r["day"] < "2026"]
        prespecified = [k for k in checks if "linear_" in k]
        outcome[venue] = {
            "later": {k: market.score(y, p) for k, p in forecasts.items()},
            "later_event_dates": len(set(dates)),
            "selected": data["winner"],
            "control": data["benchmark"],
            "prior_2025_fixed": {
                k: market.score(np.array([r["winner_a"] for r in earlier]), predict(k, [], earlier))
                for k in ("market_raw", *prespecified)
            },
            "paired_vs_market": {k: market.delta(y, forecasts[k], baseline, dates) for k in checks},
            "selected_vs_market_control": market.delta(
                y, forecasts[data["winner"]], control, dates
            ),
        }
        if venue == "kalshi":
            outcome[venue]["five_point_replay"] = {
                k: market.replay(later, forecasts[k]) for k in checks
            }
        for i, r in enumerate(later):
            output_rows.append(
                dict(
                    venue=venue,
                    bout_id=r["id"],
                    day=r["day"],
                    y=int(y[i]),
                    **{k: float(p[i]) for k, p in forecasts.items()},
                )
            )
    write_csv(HERE / "market_later_predictions.csv", output_rows)
    write_json(HERE / "market_metrics.json", outcome)
    for venue, values in outcome.items():
        print(venue, "selected", values["selected"], flush=True)
        keys = ("market_raw", "sigmoid:linear_25", OLDER, values["selected"])
        for key in dict.fromkeys(keys):
            print(key, values["later"][key], flush=True)


if __name__ == "__main__":
    {"select": select, "evaluate": evaluate}[sys.argv[1]]()
