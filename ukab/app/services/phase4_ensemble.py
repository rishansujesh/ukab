"""Chronological, calibrated UFC ensembles. No market or execution logic.

Disagreement describes seed / event-bootstrap variation, not a confidence interval.
Only load bundles you trust: sklearn preprocessing/calibration use joblib.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.impute import SimpleImputer

from ukab.app.services.phase4_dataset import (
    FEATURE_SCHEMA_VERSION,
    binary_metrics,
    build_pairwise_examples,
    split_rows_train_cal_test,
    to_matrix,
    validate_rows,
)
from ukab.app.services.phase4_xgboost_calibrated import (
    _apply_calibrator,
    _fit_calibrator,
    _get_xgb_classifier,
    _reliability_rows,
)


@dataclass(frozen=True)
class EnsembleOptions:
    # Deliberate upper boundary: later fights remain reserved for external evaluation.
    development_end: date = date(2026, 4, 25)
    seeds: tuple[int, ...] = (42, 73, 101, 137, 211, 307, 401)
    event_bootstrap: bool = True
    calibration_method: str = "isotonic"
    n_estimators: int = 300
    learning_rate: float = 0.03
    max_depth: int = 3
    n_jobs: int = 2
    probability_floor: float = 1e-6

    def validate(self) -> None:
        if len(self.seeds) < 2 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Use at least two distinct ensemble seeds.")
        if not 0 < self.probability_floor < 0.5:
            raise ValueError("Probability floor must lie between zero and 0.5.")
        if self.calibration_method not in {"isotonic", "sigmoid"}:
            raise ValueError("Unsupported calibration method.")
        if self.n_estimators < 1 or self.max_depth < 1 or self.learning_rate <= 0:
            raise ValueError("Invalid XGBoost parameters.")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No predictions to export.")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fit_rows(rows: list[dict[str, Any]], seed: int, bootstrap: bool) -> list[dict[str, Any]]:
    if not bootstrap:
        return rows
    # Resample whole event dates before mirroring. Preserve paired fighter examples.
    groups: dict[date, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["event_date"], []).append(row)
    days = list(groups)
    sampled = np.random.default_rng(seed).integers(0, len(days), size=len(days))
    return [r for index in sampled for r in groups[days[int(index)]]]


def _predict_member(
    model: Any, imputer: Any, rows: list[dict[str, Any]], columns: list[str]
) -> np.ndarray:
    # No outcomes are accessed during inference. build_pairwise_examples needs a
    # placeholder label solely for its existing row representation.
    examples = build_pairwise_examples([dict(r, label_model_fighter_a_win=0) for r in rows])
    x, _ = to_matrix(examples, columns)
    p = np.asarray(model.predict_proba(imputer.transform(x))[:, 1], dtype=float)
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid member probabilities.")
    return np.asarray((p[0::2] + 1.0 - p[1::2]) / 2.0, dtype=float)


def _symmetric_calibration(calibrator: Any, method: str, p: np.ndarray, floor: float) -> np.ndarray:
    a = _apply_calibrator(calibrator, method, p)
    b = _apply_calibrator(calibrator, method, 1.0 - p)
    return np.asarray(np.clip((a + 1.0 - b) / 2.0, floor, 1.0 - floor), dtype=float)


def _calibrator(method: str, p: np.ndarray, y: np.ndarray) -> Any:
    # Learn the transformation at the final bout-probability level. Complementary
    # orientations avoid alphabetical-name imbalance in this calibration stage.
    return _fit_calibrator(method, np.concatenate([p, 1 - p]), np.concatenate([y, 1 - y]))


def score(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    result = binary_metrics(y, p, (p >= 0.5).astype(int))
    bins, ece, mce = _reliability_rows(p, y)
    result.update(ece=ece, mce=mce, reliability_bins=bins, bouts=len(y))
    return result


class EnsembleBundle:
    def __init__(
        self,
        members: list[tuple[Any, Any]],
        calibrator: Any,
        single: tuple[Any, Any],
        single_calibrator: Any,
        columns: list[str],
        manifest: dict[str, Any],
    ) -> None:
        self.members = members
        self.calibrator = calibrator
        self.single = single
        self.single_calibrator = single_calibrator
        self.columns = columns
        self.manifest = manifest

    def predict(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            raise ValueError("No rows for inference.")
        members = np.stack([_predict_member(m, imp, rows, self.columns) for m, imp in self.members])
        mean = np.mean(members, axis=0)
        method = self.manifest["options"]["calibration_method"]
        p = _symmetric_calibration(
            self.calibrator, method, mean, self.manifest["options"]["probability_floor"]
        )
        single = _symmetric_calibration(
            self.single_calibrator,
            method,
            _predict_member(*self.single, rows, self.columns),
            self.manifest["options"]["probability_floor"],
        )
        out = []
        for i, row in enumerate(rows):
            item = {
                key: row[key]
                for key in (
                    "bout_id",
                    "event_date",
                    "model_fighter_a_id",
                    "model_fighter_b_id",
                    "model_fighter_a_name",
                    "model_fighter_b_name",
                )
                if key in row
            }
            item.update(
                p_ensemble_raw=float(mean[i]),
                p_ensemble_calibrated=float(p[i]),
                p_single_calibrated=float(single[i]),
                member_raw_std=float(np.std(members[:, i], ddof=1)),
                member_raw_min=float(np.min(members[:, i])),
                member_raw_max=float(np.max(members[:, i])),
                member_raw_q10=float(np.quantile(members[:, i], 0.1)),
                member_raw_q90=float(np.quantile(members[:, i], 0.9)),
                either_low_sample_flag=bool(row.get("either_low_sample_flag", False)),
                either_debut_flag=bool(
                    row.get("fighter_a_debut_flag", False) or row.get("fighter_b_debut_flag", False)
                ),
                missing_features=sum(row[c] is None for c in self.columns),
            )
            for j, seed in enumerate(self.manifest["options"]["seeds"]):
                item[f"member_{seed}_raw"] = float(members[j, i])
            out.append(item)
        return out

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, (model, imp) in enumerate([*self.members, self.single]):
            model_path, imp_path = out / f"member_{i}.json", out / f"imputer_{i}.joblib"
            model.save_model(model_path)
            joblib.dump(imp, imp_path)
            paths.extend([model_path, imp_path])
        for name, obj in (
            ("calibrator.joblib", self.calibrator),
            ("single_calibrator.joblib", self.single_calibrator),
        ):
            path = out / name
            joblib.dump(obj, path)
            paths.append(path)
        self.manifest["files_sha256"] = {p.name: _hash_file(p) for p in paths}
        write_json(out / "manifest.json", self.manifest)

    @classmethod
    def load(cls, out: Path) -> EnsembleBundle:
        manifest = json.loads((out / "manifest.json").read_text())
        if manifest["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
            raise ValueError("Feature transformation version mismatch.")
        for name, checksum in manifest["files_sha256"].items():
            if Path(name).name != name or _hash_file(out / name) != checksum:
                raise ValueError(f"Bundle integrity check failed: {name}")
        models = []
        for i in range(len(manifest["options"]["seeds"]) + 1):
            model = _get_xgb_classifier()()
            model.load_model(out / f"member_{i}.json")
            models.append((model, joblib.load(out / f"imputer_{i}.joblib")))
        return cls(
            models[:-1],
            joblib.load(out / "calibrator.joblib"),
            models[-1],
            joblib.load(out / "single_calibrator.joblib"),
            manifest["feature_columns"],
            manifest,
        )


def fit_bundle(
    train: list[dict[str, Any]],
    cal: list[dict[str, Any]],
    columns: list[str],
    options: EnsembleOptions,
) -> EnsembleBundle:
    options.validate()
    validate_rows(train)
    validate_rows(cal)
    if train[-1]["event_date"] >= cal[0]["event_date"]:
        raise ValueError("Training dates must precede all calibration dates.")
    if cal[-1]["event_date"] > options.development_end:
        raise ValueError("Calibration exceeds the locked development boundary.")
    if {r["bout_id"] for r in train} & {r["bout_id"] for r in cal}:
        raise ValueError("Overlapping train/calibration bouts.")
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Feature columns must be unique and nonempty.")
    y_cal = np.array([r["label_model_fighter_a_win"] for r in cal], dtype=int)

    def fit(seed: int, bootstrap: bool) -> tuple[Any, Any]:
        fitting_rows = _fit_rows(train, seed, bootstrap)
        x, y = to_matrix(build_pairwise_examples(fitting_rows), columns)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x = imputer.fit_transform(x)
        model = _get_xgb_classifier()(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=options.n_estimators,
            learning_rate=options.learning_rate,
            max_depth=options.max_depth,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=options.n_jobs,
        )
        model.fit(x, y)
        return model, imputer

    members = [fit(seed, options.event_bootstrap) for seed in options.seeds]
    cal_mean = np.mean([_predict_member(*m, cal, columns) for m in members], axis=0)
    single = fit(42, False)
    single_cal = _predict_member(*single, cal, columns)
    rows_hash = hashlib.sha256(
        json.dumps(
            {"columns": columns, "train": train, "calibration": cal},
            sort_keys=True,
            default=str,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    manifest = {
        "bundle_version": 1,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "options": asdict(options),
        "feature_columns": columns,
        "fit_data_sha256": rows_hash,
        "train_date_min": str(train[0]["event_date"]),
        "train_date_max": str(train[-1]["event_date"]),
        "calibration_date_min": str(cal[0]["event_date"]),
        "fit_date_max": str(cal[-1]["event_date"]),
        "fit_bout_ids": [int(r["bout_id"]) for r in [*train, *cal]],
        "train_bouts": len(train),
        "calibration_bouts": len(cal),
        "versions": {
            p: importlib.metadata.version(p) for p in ("numpy", "scikit-learn", "xgboost", "joblib")
        },
        "disagreement_definition": "Sample SD of raw symmetry-adjusted member probabilities; "
        "seed/event-bootstrap variability, not a confidence interval.",
    }
    return EnsembleBundle(
        members,
        _calibrator(options.calibration_method, cal_mean, y_cal),
        single,
        _calibrator(options.calibration_method, single_cal, y_cal),
        columns,
        manifest,
    )


def evaluate(
    bundle: EnsembleBundle, rows: list[dict[str, Any]], *, external: bool = False
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    validate_rows(rows)
    if rows[0]["event_date"].isoformat() <= bundle.manifest["fit_date_max"]:
        raise ValueError("Evaluation must be strictly after training AND calibration.")
    ids = {int(r["bout_id"]) for r in rows}
    if ids & set(bundle.manifest["fit_bout_ids"]):
        raise ValueError("Evaluation contains a fitted bout.")
    if external and rows[0]["event_date"].isoformat() <= str(
        bundle.manifest["options"]["development_end"]
    ):
        raise ValueError("External evaluation must follow the locked development period.")
    predictions = bundle.predict(rows)
    y = np.array([r["label_model_fighter_a_win"] for r in rows], dtype=int)
    p = np.array([r["p_ensemble_calibrated"] for r in predictions])
    std = np.array([r["member_raw_std"] for r in predictions])
    for r, target in zip(predictions, y, strict=True):
        r["label_model_fighter_a_win"] = int(target)
    report: dict[str, Any] = {
        "evaluation_kind": "external_frozen" if external else "development_holdout",
        "date_min": str(rows[0]["event_date"]),
        "date_max": str(rows[-1]["event_date"]),
        "ensemble_calibrated": score(y, p),
        "ensemble_raw": score(y, np.array([r["p_ensemble_raw"] for r in predictions])),
        "single_calibrated": score(y, np.array([r["p_single_calibrated"] for r in predictions])),
        "constant_50_percent": score(y, np.full(len(y), 0.5)),
        "disagreement": {
            "mean_std": float(np.mean(std)),
            "max_std": float(np.max(std)),
            "definition": bundle.manifest["disagreement_definition"],
        },
    }
    # Boundaries come from calibration predictions, never from test labels.
    thresholds = bundle.manifest.get("disagreement_thresholds", [])
    masks = [np.ones(len(y), dtype=bool)]
    names = ["all"]
    if len(thresholds) == 2:
        low, high = thresholds
        masks += [std <= low, (std > low) & (std <= high), std > high]
        names += ["low_disagreement", "medium_disagreement", "high_disagreement"]
    for key in ("either_low_sample_flag", "either_debut_flag"):
        masks.append(np.array([r[key] for r in predictions], dtype=bool))
        names.append(key)
    report["subgroups"] = {
        name: score(y[mask], p[mask]) if np.any(mask) else {"bouts": 0}
        for name, mask in zip(names, masks, strict=True)
    }
    errors = (p - y) ** 2
    report["disagreement"]["correlation_with_squared_error"] = (
        float(np.corrcoef(std, errors)[0, 1])
        if len(y) > 2 and np.std(std) > 1e-12 and np.std(errors) > 1e-12
        else None
    )
    report["interpretation"] = (
        "Descriptive diagnostics only; disagreement has not been validated as a trade gate. "
        "Historical holdouts already inspected during development are not pristine test data."
    )
    return report, predictions


def train_ensemble(
    rows: list[dict[str, Any]], columns: list[str], options: EnsembleOptions, out: Path
) -> dict[str, Any]:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new output directory; existing runs are immutable.")
    validate_rows(rows)
    if rows[-1]["event_date"] > options.development_end:
        raise ValueError("Dataset exceeds development_end. Reserve later fights for testing.")
    train, cal, test = split_rows_train_cal_test(rows, 0.6, 0.2)
    bundle = fit_bundle(train, cal, columns, options)
    cal_predictions = bundle.predict(cal)
    thresholds = np.quantile([r["member_raw_std"] for r in cal_predictions], [1 / 3, 2 / 3])
    bundle.manifest["disagreement_thresholds"] = thresholds.tolist()
    bundle.manifest["development_test_bout_ids"] = [int(r["bout_id"]) for r in test]
    bundle.manifest["evaluation_policy"] = "Freeze before ingesting post-development fights."
    report, predictions = evaluate(bundle, test)
    from ukab.app.services.phase4_validation import event_bootstrap_intervals

    report["performance_intervals"] = event_bootstrap_intervals(predictions)
    bundle.save(out)
    write_json(out / "metrics.json", report)
    write_predictions(out / "test_predictions_bout_level.csv", predictions)
    # Retain all calibration outputs to make uncertainty bins auditable.
    write_predictions(out / "calibration_predictions_bout_level.csv", cal_predictions)
    return report
