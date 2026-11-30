"""Build verified, chronological experiment arrays without loading held outcomes."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "ukab_pre_cutoff_study_v1"
ABLATION = HERE.parent / "ukab_composite_ablation_v1"
BENCHMARK = HERE.parent / "ukab_market_benchmark_v1"
sys.path[:0] = [str(ARCHIVE), str(ABLATION)]

from features import CUTOFF, neutral_targets, produce, read_external  # noqa: E402
from legacy_features import augment  # noqa: E402


def snapshot(name):
    file = ARCHIVE / name
    data = (
        file.read_bytes()
        if file.exists()
        else gzip.decompress(file.with_suffix(file.suffix + ".gz").read_bytes())
    )
    lock = json.loads((ARCHIVE / "freeze_manifest.json").read_text())
    if hashlib.sha256(data).hexdigest() != lock["file_checksums"][name]:
        raise ValueError(f"Snapshot digest mismatch for {name}")
    return pickle.loads(data)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def columns_from(case):
    return sorted(
        k
        for k in case[2]
        if k.split("_")[0] in {"base", "exp", "ctx", "rating", "composites", "interactions"}
    )


def market_rows():
    return {
        int(row["id"]): row for row in read_csv(BENCHMARK / "fight_by_fight_market_comparison.csv")
    }


def export(path, cases, targets, labels=None, quote_rows=None, sportsbook=True):
    targets = {r["id"]: r for r in targets}
    ids = [r[0] for r in cases]
    cols = columns_from(cases[0])
    assert len(set(ids)) == len(ids) == len(targets)
    rows = [targets[i] for i in ids]
    x = np.array([[[r[j][k] for k in cols] for j in (2, 3)] for r in cases], dtype=float)
    quotes, metadata, age = [], [], []
    for target in rows:
        record = (quote_rows or {}).get(target["id"], {})
        p = record.get("market_p_a")
        if p:
            assert str(target["day"]) == record["day"]
            assert (target["name_a"], target["name_b"]) == (record["a"], record["b"])
            quote = np.datetime64(record["quote_utc"].split("+")[0], "s")
            cutoff = np.datetime64(record["cutoff_utc"].split("+")[0], "s")
            minutes = float((cutoff - quote) / np.timedelta64(1, "m"))
            assert 0 <= minutes < 30
            spread = (
                float(record["ask_a"])
                - float(record["bid_a"])
                + float(record["ask_b"])
                - float(record["bid_b"])
            ) / 2
        else:
            minutes = spread = np.nan
        age.append(minutes)
        quotes.append(float(p) if p else np.nan)
        book = record.get("sportsbook_prob_a") if sportsbook else None
        metadata.append((spread, float(book) if book else np.nan))
        if labels is not None and record:
            assert int(record["y"]) == labels[target["id"]]
    spread, book = np.asarray(metadata).T
    payload = {
        "ids": ids,
        "days": [str(r[1]) for r in cases],
        "names": [(r["name_a"], r["name_b"]) for r in rows],
        "columns": cols,
        "x": x,
        "kalshi": quotes,
        "sportsbook": book,
        "spread": spread,
        "age": age,
    }
    if labels is not None:
        assert max(r[1] for r in cases) <= CUTOFF
        payload["y"] = [labels[i] for i in ids]
    np.savez_compressed(path, **payload)


def development(out):
    history = snapshot("history_pre_cutoff.pkl")
    rolling, _, labels = snapshot("historical_features.pkl")
    targets = neutral_targets([r for r in history[0] if r["id"] in labels], history[3])
    cases = augment(history, targets, rolling)
    export(out, cases, targets, labels, market_rows())


def target_csv(out):
    with (ARCHIVE / "external_predictions_before_labels.csv").open(newline="") as stream:
        original = list(csv.DictReader(stream))
    assert len(original) == 304
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "day", "a", "b"])
        for r in original:
            writer.writerow([r["bout_id"], r["event_date"], r["fighter_a"], r["fighter_b"]])


def external(out, quotes):
    history = snapshot("history_pre_cutoff.pkl")
    original = read_csv(ARCHIVE / "external_predictions_before_labels.csv")
    ids = {int(r["bout_id"]) for r in original}
    assert len(ids) == 304
    targets = neutral_targets(read_external(ids), history[3])
    dates = {int(r["bout_id"]): (r["event_date"], r["fighter_a"], r["fighter_b"]) for r in original}
    assert all(dates[r["id"]] == (str(r["day"]), r["name_a"], r["name_b"]) for r in targets)
    cases = augment(history, targets, produce(*history, targets, freeze=CUTOFF), freeze=CUTOFF)
    market = {int(r["id"]): r for r in read_csv(quotes)} if quotes else {}
    assert market.keys() <= ids
    export(out, cases, targets, quote_rows=market, sportsbook=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["develop", "targets", "external"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--quotes", type=Path)
    options = parser.parse_args()
    if options.action == "develop":
        development(options.out)
    elif options.action == "targets":
        target_csv(options.out)
    else:
        external(options.out, options.quotes)
