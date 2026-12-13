"""Recompute archived scores and decompose the locked odds-input finalists."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
from evaluate import (
    ARCHIVE,
    HERE,
    HISTORICAL_CHECK,
    VENUES,
    bundle_forecast,
    read_csv,
    read_json,
    save_json,
    trained,
    verified,
)
from search import FINAL, file_digest, fold_index, read_arrays, score
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ODDS_FINALISTS = (
    "matched_stock_fighter",
    "matched_tuned_fighter",
    "matched_stock_odds",
    "matched_tuned_odds",
)


def verify_metrics(rows, columns, metrics, y):
    assert len(y) == len(rows)
    for label, expected in metrics["results"].items():
        p = np.array([float(r[columns + label]) for r in rows])
        assert expected["n"] == len(rows)
        assert expected["correct"] == np.count_nonzero((p >= 0.5) == y)
        assert abs(expected["brier"] - brier_score_loss(y, p)) < 1e-12
        assert abs(expected["log_loss"] - log_loss(y, p.clip(1e-7, 1 - 1e-7))) < 1e-12
        assert abs(expected["auc"] - roc_auc_score(y, p)) < 1e-12


def verify_quote_log(run, forecast):
    quotes = read_csv(run / "external_quotes.csv")
    assert len(quotes) == len({r["id"] for r in quotes}) == len(forecast) == 304
    assert not {"winner", "y", "result"} & quotes[0].keys()
    index = {r["bout_id"]: r for r in forecast}
    for row in quotes:
        saved = index[row["id"]]
        assert tuple(row[k] for k in ("day", "a", "b")) == tuple(
            saved[k] for k in ("day", "a", "b")
        )
        if row["reason"] != "Scored":
            assert not saved["kalshi:raw_market"]
            continue
        quote, cutoff, start = [
            datetime.fromisoformat(row[name])
            for name in ("quote_utc", "cutoff_utc", "espn_start_utc")
        ]
        assert cutoff == start - timedelta(hours=2)
        assert cutoff - timedelta(minutes=30) < quote <= cutoff
        ba, aa, bb, ab = [float(row[name]) for name in ("bid_a", "ask_a", "bid_b", "ask_b")]
        assert 0 < ba <= aa < 1 and 0 < bb <= ab < 1
        p = (ba + aa) / (ba + aa + bb + ab)
        assert abs(p - float(row["market_p_a"])) < 1e-12
        assert abs(p - float(saved["kalshi:raw_market"])) < 1e-12
    return Counter(r["reason"] for r in quotes)


def factorial(run, lock, external_y):
    data = read_arrays(run / "development.npz")
    hold = read_arrays(run / "external.npz")
    models = joblib.load(run / "frozen_models.joblib")
    output = {"historical": {}, "external": {}}
    for venue in VENUES:
        specs = lock["market"][venue]["trees"]
        prev = fold_index(data, HISTORICAL_CHECK[-1], FINAL, venue)
        nxt = np.flatnonzero(np.isfinite(hold[venue]))
        earlier = output["historical"].setdefault(venue, {})
        later = output["external"].setdefault(venue, {}) if len(nxt) else None
        for name in ODDS_FINALISTS:
            setting = specs[name]
            methods = (
                ("raw", "sigmoid", "anchor_half")
                if setting["kind"] == "odds"
                else ("raw", "sigmoid")
            )
            historical = trained(data, setting, HISTORICAL_CHECK[-1])
            earlier[name] = {
                m: score(data["y"][prev], bundle_forecast(historical, data, prev, m))
                for m in methods
            }
            if later is not None:
                bundles = models[f"{venue}:{name}"]["bundles"]
                later[name] = {
                    m: score(external_y[nxt], bundle_forecast(bundles, hold, nxt, m))
                    for m in methods
                }
    return output


def audit(run):
    lock = verified(run)
    external_file = run / "external_predictions_before_labels.csv"
    manifest = read_json(run / "external_prediction_manifest.json")
    assert file_digest(external_file) == manifest["predictions_sha256"]
    assert file_digest(run / "external.npz") == manifest["feature_snapshot_sha256"]
    historical = read_csv(run / "historical_predictions.csv")
    held = read_csv(external_file)
    outcomes = {r["bout_id"]: r["winner"] for r in read_csv(ARCHIVE / "external_outcomes.csv")}
    y = np.array([int(outcomes[r["bout_id"]] == r["a"]) for r in held])
    early = read_json(run / "historical_results.json")
    late = read_json(run / "external_results.json")
    for venue, group in (("standalone", early["standalone"]), *early["market"].items()):
        rows = [r for r in historical if r["venue"] == venue]
        verify_metrics(rows, "", group, np.array([int(r["y"]) for r in rows]))
    verify_metrics(held, "", late["standalone"], y)
    for venue, group in late["market"].items():
        idx = [i for i, row in enumerate(held) if row[f"{venue}:raw_market"]]
        verify_metrics([held[i] for i in idx], f"{venue}:", group, y[idx])
    coverage = verify_quote_log(run, held)
    analysis = factorial(run, lock, y)
    save_json(
        run / "audit.json",
        {
            "verified": True,
            "quote_coverage": dict(coverage),
            "factorial_fixed_model_diagnostics": analysis,
        },
    )
    print(
        "Independently verified prediction hashes, quote timing, and every metric",
        coverage,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "run")
    audit(parser.parse_args().run)
