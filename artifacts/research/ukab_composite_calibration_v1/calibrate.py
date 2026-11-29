"""Pre-cutoff calibration search for the composites-only XGBoost challenger."""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
ABLATION = HERE.parent / "ukab_composite_ablation_v1"
sys.path.insert(0, str(ABLATION))

from ablation import ARCHIVE, check_freeze, digest, load_csv, write_csv  # noqa: E402
from features import CUTOFF, neutral_targets, produce, read_external  # noqa: E402
from legacy_features import augment  # noqa: E402
from prepare import FOLD_STARTS  # noqa: E402
from study import (  # noqa: E402
    Config,
    fit_bundle,
    metric,
    paired_bootstrap,
    predict,
    probability,
    write_json,
)

METHODS = (
    "raw",
    "sigmoid",
    "regularized_temperature",
    "segmented_logit",
    "smoothed_isotonic",
    "isotonic",
    "fixed_shrink_10",
)


def raw(bundle, rows):
    return predict(bundle, rows, "raw")[0]


def coord(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def design(z, kind):
    if kind == "regularized_temperature":
        return z[:, None]
    # Piecewise gradients through 50%, with a knot at about 73% favorite chance.
    inner = np.sign(z) * np.minimum(abs(z), 1.0)
    return np.column_stack((inner, z - inner))


def fit_transforms(b, p, y):
    p = np.asarray(p, dtype=float)
    zz = coord(p)
    methods = {"sigmoid": b["sigmoid"], "isotonic": b["isotonic"]}
    for kind in ("regularized_temperature", "segmented_logit"):
        x = design(zz, kind)
        initial = np.ones(x.shape[1])

        def objective(a):
            logits = x @ a
            return np.mean(np.logaddexp(0, logits) - logits * y) + 0.02 * np.sum((a - 1) ** 2)

        out = minimize(objective, initial, method="L-BFGS-B", bounds=[(0.25, 3)] * len(initial))
        if not out.success:
            raise RuntimeError(out.message)
        methods[kind] = out.x
    # Add 24 total probability-weighted pseudo-observations around the identity curve.
    grid = np.linspace(0.025, 0.975, 25)
    pos = np.concatenate([p, 1 - p, grid])
    labels = np.concatenate([y, 1 - y, grid])
    weights = np.r_[np.ones(2 * len(y)), np.full(len(grid), 48 / len(grid))]
    methods["smoothed_isotonic"] = IsotonicRegression(out_of_bounds="clip").fit(
        pos, labels, sample_weight=weights
    )
    return methods


def apply(method, transforms, p):
    if method == "raw":
        return p
    if method == "sigmoid":
        return probability(transforms[method], p, "sigmoid")
    p = np.asarray(p, dtype=float)
    if method in ("regularized_temperature", "segmented_logit"):
        return expit(design(coord(p), method) @ transforms[method])
    if method == "fixed_shrink_10":
        return 0.5 + 0.9 * (p - 0.5)
    iso = transforms[method]
    sym = (iso.predict(p) + 1 - iso.predict(1 - p)) / 2
    floor = 0.025 if method == "smoothed_isotonic" else 1e-6
    return np.clip(sym, floor, 1 - floor)


def cal_data(bundle, rolling, labels):
    index = {r[0]: r for r in rolling}
    cases = [index[i] for i in bundle["cal_ids"]]
    assert max(r[1] for r in cases) <= CUTOFF
    assert not set(bundle["fit_ids"]) & {r[0] for r in cases}
    return raw(bundle, cases), np.array([labels[r[0]] for r in cases])


def scores(rows, method):
    return metric([r["y"] for r in rows], [r[method] for r in rows])


def develop():
    check_freeze()
    if (HERE / "freeze.json").exists():
        raise FileExistsError("Study already frozen")
    hist = pickle.loads((ARCHIVE / "history_pre_cutoff.pkl").read_bytes())
    rolling, strict, labels = pickle.loads((ARCHIVE / "historical_features.pkl").read_bytes())
    original = joblib.load(ABLATION / "composites.joblib")
    config = dict(original["config"])
    config["groups"] = tuple(config["groups"])
    cf = Config(**config)
    targets = neutral_targets([r for r in hist[0] if r["id"] in labels], hist[3])
    target_index = {r["id"]: r for r in targets}
    rolling = augment(hist, targets, rolling)
    rolling_index = {r[0]: r for r in rolling}
    outs = {"selection": [], "confirm_strict": [], "confirm_rolling": []}
    for index, origin in enumerate(FOLD_STARTS):
        bundle = fit_bundle(cf, rolling, labels, origin)
        p, y = cal_data(bundle, rolling, labels)
        t = fit_transforms(bundle, p, y)
        original_batch = strict[origin]
        fixed = augment(
            hist,
            [target_index[r[0]] for r in original_batch],
            original_batch,
            freeze=origin - timedelta(days=1),
        )
        stages = {"selection" if index < 6 else "confirm_strict": fixed}
        if index >= 6:
            stages["confirm_rolling"] = [rolling_index[r[0]] for r in fixed]
        for phase, cases in stages.items():
            assert bundle["cal_max"] < str(cases[0][1])
            rs = raw(bundle, cases)
            probs = {m: apply(m, t, rs) for m in METHODS}
            for j, r in enumerate(cases):
                outs[phase].append(
                    dict(
                        bout_id=r[0],
                        day=str(r[1]),
                        y=labels[r[0]],
                        **{m: float(p[j]) for m, p in probs.items()},
                    )
                )

    prior = load_csv(ABLATION / "historical_predictions.csv")
    previous = {
        (r["protocol"], int(r["bout_id"])): float(r["p"])
        for r in prior
        if r["model"] == "composites"
    }
    protocols = {"selection": "selection", "confirm_strict": "strict", "confirm_rolling": "rolling"}
    for key, rs in outs.items():
        assert all(row["sigmoid"] == previous[protocols[key], row["bout_id"]] for row in rs)
    summaries = {k: {m: scores(rs, m) for m in METHODS} for k, rs in outs.items()}
    winners = {
        metric_name: min(METHODS, key=lambda m: summaries["selection"][m][metric_name])
        for metric_name in ("log_loss", "brier")
    }
    final = fit_transforms(original, *cal_data(original, rolling, labels))
    for m in METHODS:
        sample = np.array([0.02, 0.17, 0.50, 0.64, 0.99])
        assert np.max(abs(apply(m, final, sample) + apply(m, final, 1 - sample) - 1)) < 1e-7
    for phase, rs in outs.items():
        write_csv(HERE / f"{phase}.csv", rs)
    joblib.dump(final, HERE / "calibrators.joblib")
    write_json(HERE / "historical_metrics.json", {"selected": winners, "folds": summaries})
    locked = {
        "cutoff": str(CUTOFF),
        "chosen": winners,
        "final_calibration_bouts": len(original["cal_ids"]),
        "calibration_end": original["cal_max"],
        "composite_ablation_lock": digest(ABLATION / "freeze.json"),
        "files": {
            name: digest(HERE / name)
            for name in (
                "protocol.txt",
                "calibrate.py",
                "mix.py",
                "calibrators.joblib",
                "historical_metrics.json",
                "selection.csv",
                "confirm_strict.csv",
                "confirm_rolling.csv",
            )
        },
    }
    write_json(HERE / "freeze.json", locked)
    print("Historical calibration selections", winners, flush=True)


def verify():
    check_freeze()
    d = json.loads((HERE / "freeze.json").read_text())
    assert d["composite_ablation_lock"] == digest(ABLATION / "freeze.json")
    assert all(digest(HERE / name) == sha for name, sha in d["files"].items())
    return d


def external():
    lock = verify()
    old = {int(r["bout_id"]): r for r in load_csv(ABLATION / "external_predictions.csv")}
    ids = set(old)
    history = pickle.loads((ARCHIVE / "history_pre_cutoff.pkl").read_bytes())
    targets = neutral_targets(read_external(ids), history[3])
    cases = augment(history, targets, produce(*history, targets, freeze=CUTOFF), freeze=CUTOFF)
    fit = joblib.load(ABLATION / "composites.joblib")
    assert fit["cal_max"] <= str(CUTOFF)
    assert not ids.intersection(fit["fit_ids"] + fit["cal_ids"])
    transforms = joblib.load(HERE / "calibrators.joblib")
    rp = raw(fit, cases)
    ps = {k: apply(k, transforms, rp) for k in METHODS}
    ps["unchanged_challenger"] = np.array([float(old[r["id"]]["challenger"]) for r in targets])
    assert np.array_equal(ps["sigmoid"], [float(old[r["id"]]["composites"]) for r in targets])
    for r in targets:
        assert r["name_a"] == old[r["id"]]["fighter_a"] and r["name_b"] == old[r["id"]]["fighter_b"]
    file = HERE / "external_predictions.csv"
    write_csv(
        file,
        [
            dict(
                bout_id=r["id"],
                day=r["day"],
                fighter_a=r["name_a"],
                fighter_b=r["name_b"],
                **{m: float(p[j]) for m, p in ps.items()},
            )
            for j, r in enumerate(targets)
        ],
    )
    sealed = hashlib.sha256(file.read_bytes()).hexdigest()
    labels = {int(r["bout_id"]): r["winner"] for r in load_csv(ARCHIVE / "external_outcomes.csv")}
    assert set(labels) == ids
    assert all(labels[t["id"]] in (t["name_a"], t["name_b"]) for t in targets)
    y = np.array([int(labels[t["id"]] == t["name_a"]) for t in targets])
    days = [str(t["day"]) for t in targets]
    summary = {
        "locked_choices": lock["chosen"],
        "predictions_before_labels_sha256": sealed,
        "metrics": {k: metric(y, p) for k, p in ps.items()},
        "paired_95_intervals_vs_unchanged_challenger": {
            k: paired_bootstrap(y, ps[k], ps["unchanged_challenger"], days) for k in METHODS
        },
        "paired_95_intervals_vs_composite_sigmoid": {
            k: paired_bootstrap(y, ps[k], ps["sigmoid"], days) for k in METHODS if k != "sigmoid"
        },
    }
    write_json(HERE / "external_metrics.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    {"develop": develop, "external": external}[sys.argv[1]]()
