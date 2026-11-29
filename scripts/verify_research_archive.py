"""Verify archived research inputs without querying the database or fitting models."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
RESEARCH = ARTIFACTS / "research"
BASELINE = ARTIFACTS / "backtests" / "frozen_20260425_20261121"
CHALLENGER = RESEARCH / "ukab_pre_cutoff_study_v1"
MARKET = RESEARCH / "ukab_market_benchmark_v1"
BLEND = RESEARCH / "ukab_market_blend_study_v1"
COMPRESSED = (
    BASELINE / "development_v2.json",
    CHALLENGER / "history_pre_cutoff.pkl",
    CHALLENGER / "historical_features.pkl",
)


def sha256(path: Path) -> str:
    if path.exists():
        contents = path.read_bytes()
    else:
        contents = gzip.decompress(path.with_suffix(path.suffix + ".gz").read_bytes())
    return hashlib.sha256(contents).hexdigest()


def verify_manifest(directory: Path, manifest: str, field: str) -> int:
    files = json.loads((directory / manifest).read_text())[field]
    for relative_path, expected in files.items():
        path = directory / relative_path
        if sha256(path) != expected:
            raise ValueError(f"Digest mismatch: {path}")
    return len(files)


def check_count(path: Path, expected_count: int) -> None:
    with path.open(newline="") as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    if count != expected_count:
        raise ValueError(f"Expected {expected_count} rows, found {count}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inflate", action="store_true", help="Restore missing local snapshot files"
    )
    options = parser.parse_args()
    manifests = (
        (BASELINE, "freeze.json", "files"),
        (CHALLENGER, "freeze_manifest.json", "file_checksums"),
        (BLEND, "selection_lock.json", "hashes"),
    )
    n = sum(verify_manifest(*entry) for entry in manifests)
    for path, count in (
        (BASELINE / "evaluation" / "predictions.csv", 304),
        (CHALLENGER / "external_predictions_before_labels.csv", 304),
        (CHALLENGER / "external_outcomes.csv", 304),
        (MARKET / "fight_by_fight_market_comparison.csv", 571),
        (BLEND / "later_fight_predictions.csv", 262),
    ):
        check_count(path, count)
    print(f"Verified {n} manifest entries and five prediction/coverage files.")
    if options.inflate:
        for path in COMPRESSED:
            if not path.exists():
                archive = path.with_suffix(path.suffix + ".gz")
                with path.open("xb") as stream:
                    stream.write(gzip.decompress(archive.read_bytes()))
                print(f"Restored {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
