"""The archived UKAB classifier with forward-only history and calibration updates."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
import os
import pickle
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import cache
from itertools import chain
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import joblib
import numpy as np
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from ukab.app.core.sa_db import get_engine
from ukab.app.dashboard import sources

ARCHIVED_THROUGH = date(2026, 4, 25)
PROJECT = Path(__file__).resolve().parents[3]
ARCHIVE = PROJECT / "artifacts/research/ukab_pre_cutoff_study_v1"
Row = dict[str, Any]
HistoryData = tuple[list[Row], list[Row], list[Row], list[Row]]


@cache
def feature_code() -> ModuleType:
    """Keep the archived feature implementation and its cutoff isolated from research runners."""
    file = ARCHIVE / "features.py"
    spec = importlib.util.spec_from_file_location("_ukab_dashboard_features", file)
    if spec is None or spec.loader is None:
        raise RuntimeError("The archived UKAB feature code is missing.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # The service filters source data and applies each target card's own earlier-date cutoff.
    module.CUTOFF = date.max - timedelta(days=1)
    return module


@cache
def archived() -> tuple[dict[str, Any], HistoryData]:
    files = json.loads((ARCHIVE / "freeze_manifest.json").read_text())["file_checksums"]
    history_bytes = gzip.decompress((ARCHIVE / "history_pre_cutoff.pkl.gz").read_bytes())
    for name, contents in (
        ("features.py", (ARCHIVE / "features.py").read_bytes()),
        ("history_pre_cutoff.pkl", history_bytes),
        ("frozen_challenger.joblib", (ARCHIVE / "frozen_challenger.joblib").read_bytes()),
    ):
        if hashlib.sha256(contents).hexdigest() != files[name]:
            raise RuntimeError(f"UKAB archive verification failed for {name}.")
    return joblib.load(ARCHIVE / "frozen_challenger.joblib"), pickle.loads(history_bytes)


def local_history(through: date) -> tuple[HistoryData, str | None]:
    _, original = archived()
    try:
        bouts, totals, rounds, bios = feature_code().read_history()
    except (RuntimeError, OSError, SQLAlchemyError):
        return original, "Local PostgreSQL is unavailable. Showing the archived fighter history."

    added = [r for r in bouts if ARCHIVED_THROUGH < r["day"] <= through]
    ids = {r["id"] for r in added}
    if ids & {r["id"] for r in original[0]}:
        raise RuntimeError("Local bout IDs conflict with the archived UFCStats dataset.")
    bio = {r["id"]: r for r in original[3]}
    for person in bios:
        fid = person["id"]
        if fid in bio:
            old_name = sources.normalized(bio[fid]["full_name"])
            new_name = sources.normalized(person["full_name"])
            if old_name != new_name:
                if any(fid in (bout["a"], bout["b"]) for bout in added):
                    raise RuntimeError(f"Local fighter ID {fid} differs from the archive.")
        else:
            bio[fid] = person

    return (
        original[0] + added,
        original[1] + [r for r in totals if r["bout_id"] in ids],
        original[2] + [r for r in rounds if r["bout_id"] in ids],
        list(bio.values()),
    ), None


def source_keys(table: str) -> dict[str, int]:
    # Table names are selected from fixed SQL, never from a request.
    query = {
        "fighters": "SELECT ufcstats_id, id FROM fighters WHERE ufcstats_id IS NOT NULL",
        "bouts": "SELECT ufcstats_id, id FROM bouts WHERE ufcstats_id IS NOT NULL",
    }[table]
    try:
        with get_engine().connect() as connection:
            return dict(connection.execute(text(query)).tuples().all())
    except (RuntimeError, OSError, SQLAlchemyError):
        return {}


class FighterIndex:
    def __init__(self, history: HistoryData) -> None:
        self.bios = {row["id"]: row for row in history[3]}
        self.keys = source_keys("fighters")
        self.by_name: dict[str, list[int]] = {}
        self.divisions: dict[int, set[str]] = {}
        for profile in history[3]:
            self.by_name.setdefault(sources.normalized(profile["full_name"]), []).append(
                profile["id"]
            )
        for bout in history[0]:
            division = feature_code().division(bout["weight_class"])
            for fid in (bout["a"], bout["b"]):
                self.divisions.setdefault(fid, set()).add(division)

    def resolve(self, fighter: Row, division: str) -> int:
        known = fighter.get("db_id") or self.keys.get(fighter["id"])
        if known in self.bios:
            return known
        matches = self.by_name.get(sources.normalized(fighter["name"]), [])
        if len(matches) > 1:
            weight = feature_code().division(division)
            matches = [fid for fid in matches if weight in self.divisions.get(fid, set())]
            if len(matches) != 1:
                raise sources.FeedError(
                    f"Fighter history could not be matched for {fighter['name']}."
                )
        return matches[0] if matches else -int(fighter["id"], 16)


def target(fight: Row, index: FighterIndex) -> Row:
    a, b = fight["fighters"]
    ids = [index.resolve(person, fight["division"]) for person in (a, b)]
    if ids[0] == ids[1]:
        raise sources.FeedError("Both corners resolved to the same fighter.")
    return {
        "id": -int(fight["id"], 16),
        "day": date.fromisoformat(fight["day"]),
        "a": ids[0],
        "b": ids[1],
        "name_a": a["name"],
        "name_b": b["name"],
        "weight_class": fight["division"],
        "title": fight["title"],
    }


def supplement(
    history: HistoryData,
    previous: HistoryData,
    cards: list[Row],
    feed: sources.UFCStats,
) -> tuple[HistoryData, int]:
    index = FighterIndex(history)
    source_ids = source_keys("bouts")
    existing = {b["id"] for b in history[0]}
    carried = [
        b
        for b in previous[0]
        if b.get("source_key")
        and source_ids.get(b["source_key"], b["id"]) not in existing
        and b["id"] not in existing
    ]
    carried_ids = {b["id"] for b in carried}
    for person in previous[3]:
        index.bios.setdefault(person["id"], person)
    seen = {b["source_key"] for b in carried}
    missing = [
        fight
        for card in cards
        if card["state"] == "completed"
        for fight in card["fights"]
        if fight["state"] == "post"
        and fight["id"] not in seen
        and source_ids.get(fight["id"]) not in existing
    ]
    bout_rows, total_rows, round_rows = [], [], []
    for fight in missing:
        result, stats = feed.fight_detail(fight)
        row = target(fight, index)
        row["id"] = source_ids.get(fight["id"], row["id"])
        a, b = fight["fighters"]
        by_name = {sources.normalized(a["name"]): row["a"], sources.normalized(b["name"]): row["b"]}
        winner = by_name.get(sources.normalized(result["winner_name"] or ""))
        if result["winner_name"] and winner is None:
            raise sources.FeedError("A UFCStats result does not match the listed fighters.")
        if set(map(sources.normalized, stats["fighters"])) != set(by_name):
            raise sources.FeedError("UFCStats bout statistics do not match the listed fighters.")
        bout_rows.append(
            dict(
                row,
                source_key=fight["id"],
                rounds=result["round_ended"],
                seconds=result["time_ended_seconds"],
                winner=winner,
                time_format=result["time_format"],
            )
        )
        for person, fid in zip((a, b), (row["a"], row["b"]), strict=True):
            if fid < 0:
                index.bios.setdefault(
                    fid,
                    {
                        "id": fid,
                        "full_name": person["name"],
                        "dob": None,
                        "height_cm": None,
                        "reach_cm": None,
                        "stance": None,
                    },
                )
        for total in stats.get("totals", []):
            fid = by_name.get(sources.normalized(total["fighter_name"]))
            if fid is not None:
                total_rows.append(
                    {
                        "bout_id": row["id"],
                        "fighter_id": fid,
                        **{key: total.get(key) for key in sources.STATS},
                    }
                )
        for period in stats.get("rounds", []):
            fid = by_name.get(sources.normalized(period["fighter_name"]))
            if fid is not None and period["round_num"] in (1, 3):
                round_rows.append(
                    {
                        "bout_id": row["id"],
                        "fighter_id": fid,
                        "round_num": period["round_num"],
                        "sig_str_landed": period.get("sig_str_landed"),
                    }
                )
    result = (
        sorted(history[0] + carried + bout_rows, key=lambda b: (b["day"], b["id"])),
        history[1] + [r for r in previous[1] if r["bout_id"] in carried_ids] + total_rows,
        history[2] + [r for r in previous[2] if r["bout_id"] in carried_ids] + round_rows,
        list(index.bios.values()),
    )
    return result, len(bout_rows)


def matrix(cases: list[Any], columns: list[str], orientation: int) -> np.ndarray:
    return np.asarray([[r[orientation][name] for name in columns] for r in cases], dtype=float)


def raw_predictions(tree: Any, cases: list[Any], columns: list[str]) -> np.ndarray:
    a = tree.predict_proba(matrix(cases, columns, 2))[:, 1]
    b = tree.predict_proba(matrix(cases, columns, 3))[:, 1]
    return (a + 1 - b) / 2


def margins(probs: np.ndarray) -> np.ndarray:
    return logit(np.clip(probs, 1e-6, 1 - 1e-6))


def eligible_bouts(history: HistoryData) -> list[Row]:
    base, _ = archived()
    original_ids = set(base["fit_ids"]) | set(base["cal_ids"])
    return [
        b
        for b in history[0]
        if b["id"] in original_ids
        or (
            b["day"] > ARCHIVED_THROUGH
            and b["winner"] in (b["a"], b["b"])
            and not (b["weight_class"] or "").lower().startswith("women")
        )
    ]


def fit(history: HistoryData, progress: Callable[[str], None]) -> Row:
    base, _ = archived()
    targets = feature_code().neutral_targets(eligible_bouts(history), history[3])
    columns = base["columns"]
    progress("Building pre-fight feature rows")
    cases = feature_code().produce(*history, targets)
    x = np.concatenate((matrix(cases, columns, 2), matrix(cases, columns, 3)))
    y = np.array([int(b["winner"] == b["a"]) for b in targets])
    mirrored_labels = np.r_[y, 1 - y]
    days = np.array([r[1] for r in cases])
    latest = max(days)
    start = latest - timedelta(days=182)
    breaks = [start + timedelta(days=offset) for offset in (0, 61, 122, 183)]
    predictions, outcomes = [], []
    progress("Calibrating on earlier-date forecasts")
    for first, end in zip(breaks[:-1], breaks[1:], strict=True):
        earlier = np.flatnonzero(days < first)
        fold = np.flatnonzero((days >= first) & (days < end))
        if not len(fold):
            continue
        ix = np.r_[earlier, earlier + len(y)]
        tree = clone(base["models"][0]).fit(x[ix], mirrored_labels[ix])
        raw = raw_predictions(tree, [cases[j] for j in fold], columns)
        predictions.extend(raw)
        outcomes.extend(y[fold])
    if len(predictions) < 30:
        raise RuntimeError("Historical coverage is too sparse to fit probability calibration.")
    q = np.asarray(predictions)
    calibrator = LogisticRegression(fit_intercept=False, C=10)
    calibrator.fit(margins(np.r_[q, 1 - q]).reshape(-1, 1), np.r_[outcomes, 1 - np.array(outcomes)])
    slope = float(calibrator.coef_[0, 0])
    if not math.isfinite(slope) or slope <= 0:
        raise RuntimeError("The probability calibration has an invalid slope.")
    progress("Refitting UKAB on all eligible completed bouts")
    tree = clone(base["models"][0]).fit(x, mirrored_labels)
    progress("Verifying and saving the updated model")
    check = raw_predictions(tree, cases[-8:], columns)
    if not np.isfinite(check).all():
        raise RuntimeError("The updated model returned invalid probabilities.")
    return {
        "tree": tree,
        "columns": columns,
        "slope": slope,
        "trained_ids": [b["id"] for b in targets],
        "trained_through": latest.isoformat(),
        "calibration_examples": len(predictions),
        "trained_at": datetime.now(UTC).isoformat(),
    }


def atomic_save(path: Path, value: Row) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        work = Path(handle.name)
    try:
        joblib.dump(value, work, compress=3)
        os.replace(work, path)
    finally:
        work.unlink(missing_ok=True)


@dataclass
class ActiveModel:
    state: Row
    history: HistoryData
    history_note: str | None = None

    def info(self) -> Row:
        return {
            "trained_through": self.state["trained_through"],
            "calibrated_through": self.state.get(
                "calibrated_through", self.state["trained_through"]
            ),
            "history_through": max(b["day"] for b in self.history[0]).isoformat(),
            "trained_at": self.state["trained_at"],
            "training_bouts": len(self.state["trained_ids"]),
            "history_note": self.history_note,
        }


def initial(today: date) -> ActiveModel:
    base, _ = archived()
    history, note = local_history(today - timedelta(days=1))
    return ActiveModel(
        {
            "tree": base["models"][0],
            "columns": base["columns"],
            "slope": base["sigmoid"],
            "trained_ids": base["fit_ids"],
            "trained_through": base["train_max"],
            "calibrated_through": base["cal_max"],
            "trained_at": None,
        },
        history,
        note,
    )


def _as_of(history: HistoryData, before: date) -> Any:
    code = feature_code()
    replay = code.History(*history[1:])
    for day, group in code.by_day(history[0]):
        if day >= before:
            break
        replay.update_card(list(group))
    observed = [r for r in chain.from_iterable(replay.records.values()) if r.day.year < 2013]
    prior = code.summarize_rates(observed, prior=None)
    replay.prior = {k: float(v) if np.isfinite(v) else 0.0 for k, v in prior.items()}
    # These values support the other archived feature groups. The saved model uses career rates.
    replay.division_priors = {}
    return replay


def _statistics(replay: Any, fid: int, day: date, division: str) -> Row:
    career, _, _, _, rating, _ = replay.summarize(fid, day, division)
    records = replay.records.get(fid, [])
    return {
        "ufc_bouts": len(records),
        "elo": round(rating["elo"]) if records else None,
        "sig_landed": finite(career["striking"]),
        "sig_absorbed": finite(career["absorbed"]),
        "sig_accuracy": finite(career["accuracy"]),
        "takedowns": finite(15 * career["takedown"]),
        "td_defense": finite(1 - career["td_defense"]),
        "reach_cm": finite(career["reach"]),
        "days_since_last": (day - records[-1].day).days if records else None,
    }


def finite(value: float) -> float | None:
    return round(float(value), 4) if math.isfinite(value) else None


def forecast(active: ActiveModel, fight: Row, quote: Row | None) -> Row:
    row = target(fight, FighterIndex(active.history))
    replay = _as_of(active.history, row["day"])
    a, b, elo = replay.matchup(row)
    state = active.state
    raw = raw_predictions(state["tree"], [(row["id"], row["day"], a, b, elo)], state["columns"])
    p = float(expit(state["slope"] * margins(raw))[0])
    division = feature_code().division(row["weight_class"])
    m = quote["probability_a"] if quote else None
    return {
        "fight_id": fight["id"],
        "event_id": fight["event_id"],
        "day": fight["day"],
        "fighters": fight["fighters"],
        "ukab_a": p,
        "market_a": m,
        "blend_a": 0.25 * p + 0.75 * m if m is not None else None,
        "market": quote,
        "model": active.info(),
        "issued_at": datetime.now(UTC).isoformat(),
        "verified_pre_fight": row["day"] > datetime.now(sources.EASTERN).date(),
        "stats": [_statistics(replay, row[k], row["day"], division) for k in ("a", "b")],
    }
