"""Controlled restoration of the original heuristics in the frozen challenger."""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import sys
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "ukab_pre_cutoff_study_v1"
ARTIFACTS = HERE.parents[1]
OLD = ARTIFACTS / "backtests" / "frozen_20260425_20261121"
sys.path.insert(0, str(ARCHIVE))

from features import CUTOFF, neutral_targets, produce, read_external  # noqa: E402
from legacy_features import augment  # noqa: E402
from prepare import FOLD_STARTS  # noqa: E402
from study import Config, fit_bundle, metric, paired_bootstrap, predict, write_json  # noqa: E402

BASE = "challenger"
VARIANTS = {
    BASE: (),
    "composites": ("composites",),
    "interactions": ("interactions",),
    "both": ("composites", "interactions"),
}
METHOD = "sigmoid"


def load_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(records):
    return metric([r["y"] for r in records], [r["p"] for r in records])


def comparison(records, baseline):
    assert [r["bout_id"] for r in records] == [r["bout_id"] for r in baseline]
    return paired_bootstrap(
        [r["y"] for r in records],
        [r["p"] for r in records],
        [r["p"] for r in baseline],
        [r["date"] for r in records],
    )


def predictions(rows, labels, p):
    return [
        dict(bout_id=row[0], date=str(row[1]), y=labels[row[0]], p=float(q))
        for row, q in zip(rows, p, strict=True)
    ]


def checked_predictions(b, batch, labels):
    ids = {row[0] for row in batch}
    assert not ids.intersection(b["fit_ids"] + b["cal_ids"])
    assert b["cal_max"] < str(batch[0][1])
    p, _, _ = predict(b, batch, METHOD)
    return predictions(batch, labels, p)


def saved_reference(target):
    ids = {r["bout_id"] for r in target}
    same = {r["bout_id"]: r["y"] for r in target}
    original = ARTIFACTS / "models" / "xgboost_calibrated" / "test_predictions_bout_level.csv"
    ensemble = OLD / "ensemble" / "test_predictions_bout_level.csv"
    models = [
        ("original_raw", original, "p_raw_model_fighter_a_win_symmetry_adjusted"),
        ("original_isotonic", original, "p_calibrated_model_fighter_a_win_symmetry_adjusted"),
        ("frozen_ensemble_raw", ensemble, "p_ensemble_raw"),
        ("frozen_ensemble_isotonic", ensemble, "p_ensemble_calibrated"),
        ("frozen_single_isotonic", ensemble, "p_single_calibrated"),
    ]
    out = {}
    for name, path, key in models:
        rows = [r for r in load_csv(path) if int(r["bout_id"]) in ids]
        assert len(rows) == len(ids), name
        assert all(int(r["label_model_fighter_a_win"]) == same[int(r["bout_id"])] for r in rows)
        out[name] = metric(
            [int(r["label_model_fighter_a_win"]) for r in rows], [float(r[key]) for r in rows]
        )
    return out


def verify_baseline(results):
    pred = load_csv(ARCHIVE / "historical_check_predictions.csv")
    for key, label in (("strict", "strict"), ("rolling", "rolling_frozen_weights")):
        saved = {int(r["bout_id"]): float(r["p_a"]) for r in pred if r["model"] == label}
        moved = {r["bout_id"]: r["p"] for r in results[BASE][key]}
        assert saved == moved, f"Archived {key} challenger did not reproduce"
    selection = json.loads((ARCHIVE / "development_metrics.json").read_text())["selection"]
    archived = next(r for r in selection if r["name"] == "xgb_career_elo" and r["method"] == METHOD)
    for key, value in scores(results[BASE]["selection"]).items():
        assert abs(value - archived[key]) < 1e-7, key


def develop():
    archive_inputs = (
        "historical_features.pkl",
        "history_pre_cutoff.pkl",
        "frozen_challenger.joblib",
    )
    if (HERE / "freeze.json").exists():
        raise FileExistsError("Historical study already frozen")
    frozen = json.loads((ARCHIVE / "freeze_manifest.json").read_text())
    for name in archive_inputs:
        assert digest(ARCHIVE / name) == frozen["file_checksums"][name]
    history = pickle.loads((ARCHIVE / "history_pre_cutoff.pkl").read_bytes())
    rolling, strict, labels = pickle.loads((ARCHIVE / "historical_features.pkl").read_bytes())
    assert max(f["day"] for f in history[0]) <= CUTOFF
    original = joblib.load(ARCHIVE / "frozen_challenger.joblib")
    configuration = dict(original["config"])
    configuration["groups"] = tuple(configuration["groups"])
    config = Config(**configuration)
    targets = neutral_targets([r for r in history[0] if r["id"] in labels], history[3])
    target_index = {r["id"]: r for r in targets}
    rolling = augment(history, targets, rolling)
    rolling_map = {r[0]: r for r in rolling}
    strict = {
        origin: augment(
            history, [target_index[r[0]] for r in cases], cases, freeze=origin - timedelta(days=1)
        )
        for origin, cases in strict.items()
    }
    all_predictions = {}
    summaries = {}
    for name, added in VARIANTS.items():
        c = replace(config, name=name, groups=config.groups + added)
        samples = {"selection": [], "strict": [], "rolling": []}
        folds = {}
        for index, origin in enumerate(FOLD_STARTS):
            bundle = fit_bundle(c, rolling, labels, origin)
            batch = strict[origin]
            phase = "selection" if index < 6 else "strict"
            fixed_predictions = checked_predictions(bundle, batch, labels)
            samples[phase].extend(fixed_predictions)
            fold = {"fixed": scores(fixed_predictions)}
            if phase == "strict":
                rolling_predictions = checked_predictions(
                    bundle, [rolling_map[r[0]] for r in batch], labels
                )
                samples["rolling"].extend(rolling_predictions)
                fold["rolling"] = scores(rolling_predictions)
            folds[str(origin)] = fold
        summaries[name] = {**{key: scores(rows) for key, rows in samples.items()}, "by_fold": folds}
        all_predictions[name] = samples
        print(
            name,
            {
                k: {x: m[x] for x in ("correct", "log_loss", "brier")}
                for k, m in summaries[name].items()
                if k != "by_fold"
            },
            flush=True,
        )
        if name != BASE:
            final = fit_bundle(c, rolling, labels, CUTOFF + timedelta(days=1))
            assert final["fit_ids"] == original["fit_ids"]
            assert final["cal_ids"] == original["cal_ids"]
            assert final["cal_max"] <= str(CUTOFF)
            final["config"] = asdict(c)
            final["method"] = METHOD
            joblib.dump(final, HERE / f"{name}.joblib")

    verify_baseline(all_predictions)
    candidate = min(
        (k for k in VARIANTS if k != BASE), key=lambda k: summaries[k]["selection"]["log_loss"]
    )
    current, new = summaries[BASE], summaries[candidate]
    gain = current["rolling"]["log_loss"] - new["rolling"]["log_loss"]
    criteria = {
        "historical_selection_log_loss_improves": new["selection"]["log_loss"]
        < current["selection"]["log_loss"],
        "rolling_confirmation_log_loss_improves_by_0.002": gain >= 0.002,
        "rolling_confirmation_brier_does_not_worsen": new["rolling"]["brier"]
        <= current["rolling"]["brier"],
    }
    passes = all(criteria.values())
    market_gate = dict(
        candidate=candidate,
        criteria=criteria,
        passed=passes,
        chosen_fighter_model=candidate if passes else BASE,
        rolling_log_loss_improvement=gain,
    )
    report = {
        "variants": summaries,
        "legacy_saved_571": saved_reference(all_predictions[BASE]["rolling"]),
        "paired_95_intervals_vs_challenger": {
            name: {k: comparison(p, all_predictions[BASE][k]) for k, p in contents.items()}
            for name, contents in all_predictions.items()
            if name != BASE
        },
        "market_gate": market_gate,
    }
    write_json(HERE / "historical_metrics.json", report)
    write_csv(
        HERE / "historical_predictions.csv",
        [
            dict(model=name, protocol=key, **row)
            for name, contents in all_predictions.items()
            for key, block in contents.items()
            for row in block
        ],
    )
    files = [
        *(HERE / f"{m}.joblib" for m in VARIANTS if m != BASE),
        HERE / "historical_metrics.json",
        HERE / "historical_predictions.csv",
        HERE / "protocol.txt",
        HERE / "legacy_features.py",
        HERE / "ablation.py",
    ]
    write_json(
        HERE / "freeze.json",
        {
            "cutoff": str(CUTOFF),
            "inputs": {name: frozen["file_checksums"][name] for name in archive_inputs},
            "files": {f.name: digest(f) for f in files},
            "market_gate": market_gate,
        },
    )
    print("Historical decision", market_gate, flush=True)


def check_freeze():
    freeze = json.loads((HERE / "freeze.json").read_text())
    for files, directory in ((freeze["inputs"], ARCHIVE), (freeze["files"], HERE)):
        for name, sha in files.items():
            assert digest(directory / name) == sha, name
    return freeze


def external():
    check_freeze()
    if (HERE / "external_metrics.json").exists():
        raise FileExistsError("External audit already recorded")
    earlier = load_csv(ARCHIVE / "external_predictions_before_labels.csv")
    ids = {int(x["bout_id"]) for x in earlier}
    history = pickle.loads((ARCHIVE / "history_pre_cutoff.pkl").read_bytes())
    targets = neutral_targets(read_external(ids), history[3])
    cases = augment(history, targets, produce(*history, targets, freeze=CUTOFF), freeze=CUTOFF)
    base = {int(r["bout_id"]): r for r in earlier}
    forecast_rows = []
    ps = {
        BASE: np.array([float(base[t["id"]][BASE]) for t in targets]),
        **{
            name: np.array([float(base[t["id"]][name]) for t in targets])
            for name in (
                "incumbent_ensemble_raw",
                "incumbent_ensemble_calibrated",
                "incumbent_single_raw",
                "incumbent_single_calibrated",
            )
        },
    }
    for name in VARIANTS:
        if name == BASE:
            continue
        b = joblib.load(HERE / f"{name}.joblib")
        assert b["cal_max"] <= str(CUTOFF)
        assert not ids.intersection(b["fit_ids"] + b["cal_ids"])
        ps[name], _, _ = predict(b, cases, METHOD)
    for j, t in enumerate(targets):
        assert (
            t["name_a"] == base[t["id"]]["fighter_a"] and t["name_b"] == base[t["id"]]["fighter_b"]
        )
        forecast_rows.append(
            dict(
                bout_id=t["id"],
                date=t["day"],
                fighter_a=t["name_a"],
                fighter_b=t["name_b"],
                **{name: float(q[j]) for name, q in ps.items()},
            )
        )
    file = HERE / "external_predictions.csv"
    write_csv(file, forecast_rows)
    sealed = digest(file)
    winners = {int(r["bout_id"]): r["winner"] for r in load_csv(ARCHIVE / "external_outcomes.csv")}
    assert set(winners) == ids
    assert all(winners[t["id"]] in (t["name_a"], t["name_b"]) for t in targets)
    y = np.array([int(winners[t["id"]] == t["name_a"]) for t in targets])
    days = [str(t["day"]) for t in targets]
    stats = {m: metric(y, q) for m, q in ps.items()}
    write_json(
        HERE / "external_metrics.json",
        {
            "predictions_before_labels_sha256": sealed,
            "model_metrics": stats,
            "paired_95_intervals_vs_challenger": {
                k: paired_bootstrap(y, ps[k], ps[BASE], days) for k in VARIANTS if k != BASE
            },
        },
    )
    print("External scores", stats, flush=True)


def market():
    gate = check_freeze()["market_gate"]
    if not gate["passed"]:
        print("No variant passed the historical gate. Kalshi retest skipped.")
        return
    rows = load_csv(HERE / "historical_predictions.csv")
    name = gate["candidate"]
    p = {
        (r["model"], int(r["bout_id"])): float(r["p"])
        for r in rows
        if r["protocol"] == "rolling" and r["model"] in (name, BASE)
    }
    original = HERE.parent / "ukab_market_benchmark_v1" / "fight_by_fight_market_comparison.csv"
    matched = [r for r in load_csv(original) if r["reason"] == "Scored"]
    report = {}
    for key, batch in (
        ("all", matched),
        ("2025", [r for r in matched if r["day"] < "2026"]),
        ("2026", [r for r in matched if r["day"] >= "2026"]),
    ):
        y = [int(r["y"]) for r in batch]
        market_p = np.array([float(r["market_p_a"]) for r in batch])
        forecasts = {"market": market_p}
        for model in (BASE, name):
            q = np.array([p[model, int(r["id"])] for r in batch])
            forecasts[model] = q
            for weight in (0.10, 0.25):
                forecasts[f"{model}_{weight:g}"] = market_p + weight * (q - market_p)
        report[key] = {
            "models": {m: metric(y, q) for m, q in forecasts.items()},
            "paired_95_intervals_vs_market": {
                m: paired_bootstrap(y, q, market_p, [r["day"] for r in batch])
                for m, q in forecasts.items()
                if m.endswith(("0.1", "0.25"))
            },
        }
    write_json(HERE / "market_metrics.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    {"develop": develop, "external": external, "market": market}[sys.argv[1]]()
