"""Lock development choices, compare them chronologically, and seal newer forecasts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import market_residual
import numpy as np
from scipy.special import expit
from search import (
    CUTOFF,
    FINAL,
    HISTORICAL_CHECK,
    MARKET_CHECK,
    MARKET_SEARCH,
    Parameters,
    bundle_predict,
    evaluate,
    file_digest,
    fold_index,
    logits,
    read_arrays,
    score,
    train_model,
)

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "ukab_pre_cutoff_study_v1"
ABLATION = HERE.parent / "ukab_composite_ablation_v1"
STOCK = Parameters()
STANDALONE = ("base", "composites", "interactions")
VENUES = {"kalshi": "kalshi", "sportsbook": "book"}
TREE_KINDS = ("fighter", "odds", "offset")
KALSHI_TRANSFER_KINDS = ("pooled_odds", "pooled_offset")
ALL_SEEDS = (42, 149, 256)
MIX_WEIGHTS = (0.025, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50)
PENALTIES = (0.004, 0.02, 0.10, 0.40, 1.0)


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def csv_rows(path, entries):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


def spec(family, method, params=STOCK, kind="fighter", venue=None, seeds=(42,)):
    return {
        "family": family,
        "kind": kind,
        "venue": venue,
        "params": vars(params),
        "method": method,
        "seeds": list(seeds),
    }


def trained(data, config, date):
    return [
        train_model(
            data,
            config["family"],
            config["kind"],
            config["venue"],
            Parameters(**config["params"]),
            date,
            seed,
        )
        for seed in config["seeds"]
    ]


def bundle_forecast(bundles, data, idx, method):
    return np.mean([bundle_predict(b, data, idx, method) for b in bundles], axis=0)


def on_folds(data, cfg, starts, end):
    if len(cfg["seeds"]) == 1:
        out = evaluate(
            data,
            cfg["family"],
            cfg["kind"],
            cfg["venue"],
            Parameters(**cfg["params"]),
            starts,
            end,
            cfg["seeds"][0],
            (cfg["method"],),
        )
        return np.array(out["indices"]), np.array(out["predictions"][cfg["method"]])
    ids, out = [], []
    for start, stop in zip(starts, (*starts[1:], end), strict=True):
        idx = fold_index(data, start, stop, cfg["venue"])
        out.extend(bundle_forecast(trained(data, cfg, start), data, idx, cfg["method"]))
        ids.extend(idx)
    return np.array(ids), np.array(out)


def odds_inputs(data, idx, venue, standalone):
    elo = np.flatnonzero(data["columns"] == "rating_elo").item()
    if venue == "sportsbook":
        quality = (np.full(len(idx), np.nan),) * 2
    else:
        quality = (data["spread"][idx], data["age"][idx])
    return data[venue][idx], standalone[idx], data["x"][idx, 0, elo], *quality


def adjust(setting, args, coefficients=None, y=None):
    m, u, *_ = args
    method, value = setting["method"], setting.get("strength")
    if method == "raw_market":
        return m
    if method == "standalone":
        return u
    if method == "linear":
        return m + value * (u - m)
    if method == "logit":
        return expit(logits(m) + value * (logits(u) - logits(m)))
    if y is not None:
        return market_residual.fit(method, y, *args, value)
    return market_residual.predict(method, coefficients, *args)


def mix_name(setting):
    if setting["method"] == "raw_market":
        return "raw_market"
    return f"{setting['input']}:{setting['method']}:{setting['strength']}"


def build_mixes(data, venue, rolling):
    opts = [dict(input="stock_base", method="raw_market", strength=None)]
    for source in ("stock_base", "stock_composites", "tuned_base", "tuned_composites"):
        for mode in ("linear", "logit"):
            opts.extend(dict(input=source, method=mode, strength=w) for w in MIX_WEIGHTS)
        for mode in ("offset_linear", "quality_gate"):
            opts.extend(dict(input=source, method=mode, strength=p) for p in PENALTIES)
    opts.extend(dict(input="stock_base", method="market_curve", strength=p) for p in PENALTIES)
    start = "2025-01-01"
    end = "2026-01-01"
    index = fold_index(data, MARKET_SEARCH[0], end, venue)
    y = data["y"]
    outputs = {}
    for setting in opts:
        p = []
        u = rolling[setting["input"]]
        for a, b in zip(MARKET_SEARCH, (*MARKET_SEARCH[1:], end), strict=True):
            training, validation = fold_index(data, start, a, venue), fold_index(data, a, b, venue)
            train_x = odds_inputs(data, training, venue, u)
            val_x = odds_inputs(data, validation, venue, u)
            coef = None
            if setting["method"] in {"offset_linear", "quality_gate", "market_curve"}:
                assert np.isfinite(train_x[1]).all()
                coef = adjust(setting, train_x, y=y[training])
            p.extend(adjust(setting, val_x, coefficients=coef))
        outputs[mix_name(setting)] = {"spec": setting, "score": score(y[index], p)}

    result = {}
    for group, allowed in (
        ("chosen_blend", {"linear", "logit", "offset_linear", "quality_gate"}),
        ("chosen_curve", {"market_curve"}),
        ("chosen_offset", {"offset_linear"}),
        ("chosen_quality", {"quality_gate"}),
    ):
        chosen = min(
            (o for o in outputs.values() if o["spec"]["method"] in allowed),
            key=lambda o: (o["score"]["log_loss"], o["score"]["brier"]),
        )
        setting = chosen["spec"]
        coefficients = None
        if setting["method"] not in {"linear", "logit"}:
            idx = fold_index(data, start, end, venue)
            x = odds_inputs(data, idx, venue, rolling[setting["input"]])
            coefficients = adjust(setting, x, y=y[idx]).tolist()
        result[group] = dict(**chosen, coefficients=coefficients)
    return {"selected": result, "selection": outputs, "validation_n": len(index)}


def choose_selections(run):
    keys = list(STANDALONE)
    keys.extend(f"{prefix}-{kind}" for prefix in VENUES.values() for kind in TREE_KINDS)
    keys.extend(f"kalshi-{kind}" for kind in KALSHI_TRANSFER_KINDS)
    studies = {}
    for key in keys:
        file = run / f"{key}.json"
        result = read_json(file)
        expected = run / ("base_selection_data.npz" if key == "base" else "development.npz")
        if result["data_sha256"] != file_digest(expected):
            raise ValueError(f"{key} search used unexpected data")
        studies[key] = result
    return studies


def lock(run):
    if (run / "lock.json").exists():
        raise FileExistsError("Research selection already locked")
    data = read_arrays(run / "development.npz")
    assert max(data["days"]) <= CUTOFF
    studies = choose_selections(run)
    variants = {}
    for family in STANDALONE:
        s = studies[family]["selected"]
        variants[f"stock_{family}"] = spec(family, "sigmoid")
        variants[f"tuned_{family}"] = spec(family, s["method"], Parameters(**s["params"]))
        variants[f"seedmean_{family}"] = spec(
            family,
            s["method"],
            Parameters(**s["params"]),
            seeds=ALL_SEEDS,
        )
    variants["stock_base_raw"] = spec("base", "raw")
    variants["stock_composites_raw"] = spec("composites", "raw")
    variants["stock_composites_shrink"] = spec("composites", "shrink10")
    mix_sources = ("stock_base", "stock_composites", "tuned_base", "tuned_composites")
    rolling = {}
    for key in mix_sources:
        idx, p = on_folds(data, variants[key], HISTORICAL_CHECK[:2], "2026-01-01")
        arr = np.full(len(data["ids"]), np.nan)
        arr[idx] = p
        rolling[key] = arr
    all_markets = {}
    for venue, prefix in VENUES.items():
        market_specs = {}
        kinds = TREE_KINDS + (KALSHI_TRANSFER_KINDS if venue == "kalshi" else ())
        for kind in kinds:
            s = studies[f"{prefix}-{kind}"]["selected"]
            market_specs[f"matched_tuned_{kind}"] = spec(
                "composites",
                s["method"],
                Parameters(**s["params"]),
                kind,
                venue,
            )
            if kind in TREE_KINDS:
                market_specs[f"matched_stock_{kind}"] = spec(
                    "composites", "sigmoid", STOCK, kind, venue
                )
                market_specs[f"matched_stock_{kind}_raw"] = spec(
                    "composites", "raw", STOCK, kind, venue
                )
        market_specs["market_only_tree"] = spec("composites", "raw", STOCK, "market_only", venue)
        all_markets[venue] = {"trees": market_specs, **build_mixes(data, venue, rolling)}
    record = {
        "standalone": variants,
        "market": all_markets,
        "cutoff": CUTOFF,
        "inputs": {
            path.name: file_digest(path)
            for path in (
                run / "development.npz",
                *(run / f"{name}.json" for name in studies),
            )
        },
        "code": {
            name: file_digest(HERE / name)
            for name in (
                "protocol.md",
                "search.py",
                "prepare_data.py",
                "evaluate.py",
                "market_residual.py",
                "quote_extension.py",
            )
        },
    }
    save_json(run / "lock.json", record)
    bundles = {}
    all_cfg = [(k, v) for k, v in variants.items()]
    all_cfg.extend(
        (f"{venue}:{name}", cfg)
        for venue, market in all_markets.items()
        for name, cfg in market["trees"].items()
    )
    # Reuse trees across calibration comparisons.
    cache = {}
    for name, cfg in all_cfg:
        key = json.dumps({k: v for k, v in cfg.items() if k != "method"}, sort_keys=True)
        if key not in cache:
            cache[key] = trained(data, cfg, FINAL)
        bundles[name] = {"method": cfg["method"], "bundles": cache[key]}
    joblib.dump(bundles, run / "frozen_models.joblib", compress=3)
    save_json(
        run / "frozen_model_digest.json",
        {
            "lock": file_digest(run / "lock.json"),
            "models": file_digest(run / "frozen_models.joblib"),
        },
    )
    print("Locked standalone configurations, market combinations and final trees", flush=True)


def verified(run):
    record = read_json(run / "lock.json")
    for key, root in (("inputs", run), ("code", HERE)):
        for filename, expected in record[key].items():
            if file_digest(root / filename) != expected:
                raise ValueError(f"Frozen {key} changed: {filename}")
    hashes = read_json(run / "frozen_model_digest.json")
    for label, name in (("lock", "lock.json"), ("models", "frozen_models.joblib")):
        if hashes[label] != file_digest(run / name):
            raise ValueError(f"Frozen {label} changed")
    return record


def paired(y, p, base, days):
    y, p, base = map(np.asarray, (y, p, base))
    a, b = np.clip(p, 1e-7, 1 - 1e-7), np.clip(base, 1e-7, 1 - 1e-7)
    diff = np.column_stack(
        (
            (p - y) ** 2 - (base - y) ** 2,
            -y * (np.log(a) - np.log(b)) - (1 - y) * (np.log1p(-a) - np.log1p(-b)),
            ((p >= 0.5) == y).astype(int) - ((base >= 0.5) == y),
        )
    )
    groups = [np.flatnonzero(days == d) for d in np.unique(days)]
    rng = np.random.default_rng(5341)
    boot = [
        diff[np.concatenate([groups[j] for j in r])].mean(axis=0)
        for r in rng.integers(len(groups), size=(2500, len(groups)))
    ]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    return {
        m: {"difference": float(d), "ci95": [float(a), float(b)]}
        for m, d, a, b in zip(
            ("brier", "log_loss", "accuracy"), diff.mean(axis=0), lo, hi, strict=True
        )
    }


def report(y, forecasts, days, control):
    results, intervals = {}, {}
    for key, p in forecasts.items():
        results[key] = score(y, p)
        if key != control:
            intervals[key] = paired(y, p, forecasts[control], days)
    return dict(
        results=results,
        compared_to=control,
        paired_intervals=intervals,
        passes_all_three=[
            key
            for key, v in results.items()
            if v["correct"] >= results[control]["correct"]
            and v["brier"] < results[control]["brier"]
            and v["log_loss"] < results[control]["log_loss"]
        ],
    )


def additional_standalone(p):
    p["tuned_two_family_mean"] = (p["tuned_base"] + p["tuned_composites"]) / 2


def market_predictions(data, idx, venue, section, standalone, trees):
    controls = {
        "raw_market": data[venue][idx],
        "full_fighter_stock": standalone["stock_base"][idx],
        "full_fighter_tuned": standalone["tuned_base"][idx],
        "blend_75_25_old": (data[venue][idx] * 0.75 + standalone["stock_base"][idx] * 0.25),
        "blend_75_25_composites": (
            data[venue][idx] * 0.75 + standalone["stock_composites"][idx] * 0.25
        ),
        "blend_75_25_tuned": (data[venue][idx] * 0.75 + standalone["tuned_composites"][idx] * 0.25),
    }
    additional = {}
    for key, item in section["selected"].items():
        s = item["spec"]
        x = odds_inputs(data, idx, venue, standalone[s["input"]])
        additional[key] = adjust(s, x, coefficients=item["coefficients"])
    return controls | trees | additional


def historical(run):
    cfg = verified(run)
    data = read_arrays(run / "development.npz")
    rows = fold_index(data, HISTORICAL_CHECK[0], FINAL)
    p = {}
    for name, settings in cfg["standalone"].items():
        idx, p[name] = on_folds(data, settings, HISTORICAL_CHECK, FINAL)
        assert np.array_equal(idx, rows)
    additional_standalone(p)
    expanded = {k: np.full(len(data["ids"]), np.nan) for k in p}
    for key, values in p.items():
        expanded[key][rows] = values
    ys, days = data["y"][rows], data["days"][rows]
    assert len(rows) == 571 and score(ys, p["stock_base"])["correct"] == 378
    assert score(ys, p["stock_composites"])["correct"] == 373
    results = {"standalone": report(ys, p, days, "stock_base"), "market": {}}
    predictions = [
        dict(
            venue="standalone",
            bout_id=int(data["ids"][i]),
            day=data["days"][i],
            y=int(ys[n]),
            **{k: float(v[n]) for k, v in p.items()},
        )
        for n, i in enumerate(rows)
    ]
    for venue, section in cfg["market"].items():
        rows = fold_index(data, MARKET_CHECK[0], FINAL, venue)
        trees = {}
        for name, cfg in section["trees"].items():
            idx, trees[name] = on_folds(data, cfg, MARKET_CHECK, FINAL)
            assert np.array_equal(idx, rows)
        forecast = market_predictions(data, rows, venue, section, expanded, trees)
        ys, days = data["y"][rows], data["days"][rows]
        results["market"][venue] = report(ys, forecast, days, "raw_market")
        predictions.extend(
            dict(
                venue=venue,
                bout_id=int(data["ids"][i]),
                day=data["days"][i],
                y=int(ys[n]),
                **{k: float(v[n]) for k, v in forecast.items()},
            )
            for n, i in enumerate(rows)
        )
    fields = dict.fromkeys(k for row in predictions for k in row)
    csv_rows(
        run / "historical_predictions.csv",
        [{k: row.get(k, "") for k in fields} for row in predictions],
    )
    save_json(run / "historical_results.json", results)
    print("Evaluated historical confirmation after selection lock", flush=True)


def sealed_forecasts(run):
    record = verified(run)
    data = read_arrays(run / "external.npz")
    historical_data = read_arrays(run / "development.npz")
    assert np.array_equal(data["columns"], historical_data["columns"])
    assert "y" not in data and min(data["days"]) > CUTOFF and len(data["ids"]) == 304
    assert not set(data["ids"]) & set(historical_data["ids"])
    bundles = joblib.load(run / "frozen_models.joblib")
    for artifact in bundles.values():
        for b in artifact["bundles"]:
            assert not set(data["ids"]) & (set(b["fit_ids"]) | set(b["cal_ids"]))
    rows = np.arange(len(data["ids"]))
    p = {}
    for key in record["standalone"]:
        item = bundles[key]
        p[key] = bundle_forecast(item["bundles"], data, rows, item["method"])
    additional_standalone(p)
    historical_base = {
        int(row["bout_id"]): row
        for row in read_csv(ARCHIVE / "external_predictions_before_labels.csv")
    }
    historical_comp = {
        int(row["bout_id"]): row for row in read_csv(ABLATION / "external_predictions.csv")
    }
    for field, original, name in (
        ("stock_base", historical_base, "challenger"),
        ("stock_composites", historical_comp, "composites"),
    ):
        ref = np.array([float(original[i][name]) for i in data["ids"]])
        if not np.allclose(p[field], ref, atol=1e-7, rtol=1e-7):
            raise ValueError(f"Older frozen forecasts changed for {field}")
        if field == "stock_base":
            # Original raw archive rounds sigmoid floats to 8 decimals for presentation.
            assert np.array_equal(p[field] >= 0.5, ref >= 0.5)
    rows = [
        dict(bout_id=int(i), day=d, a=a, b=b, **{key: float(v[j]) for key, v in p.items()})
        for j, (i, d, (a, b)) in enumerate(
            zip(data["ids"], data["days"], data["names"], strict=True)
        )
    ]
    for venue, section in record["market"].items():
        idx = np.flatnonzero(np.isfinite(data[venue]))
        if not len(idx):
            continue
        tree_forecasts = {}
        for name in section["trees"]:
            item = bundles[f"{venue}:{name}"]
            tree_forecasts[name] = bundle_forecast(item["bundles"], data, idx, item["method"])
        forecast = market_predictions(data, idx, venue, section, p, tree_forecasts)
        for j, i in enumerate(idx):
            rows[i].update({f"{venue}:{key}": float(v[j]) for key, v in forecast.items()})
    fields = dict.fromkeys(k for row in rows for k in row)
    csv_rows(
        run / "external_predictions_before_labels.csv",
        [{k: r.get(k, "") for k in fields} for r in rows],
    )
    save_json(
        run / "external_prediction_manifest.json",
        {
            "predictions_sha256": file_digest(run / "external_predictions_before_labels.csv"),
            "feature_snapshot_sha256": file_digest(run / "external.npz"),
            "research_lock_sha256": file_digest(run / "lock.json"),
            "frozen_models_sha256": file_digest(run / "frozen_models.joblib"),
        },
    )
    print("Saved and sealed 304 outcome-independent forecasts", flush=True)


def score_external(run):
    manifest = read_json(run / "external_prediction_manifest.json")
    file = run / "external_predictions_before_labels.csv"
    if file_digest(file) != manifest["predictions_sha256"]:
        raise ValueError("Sealed predictions changed before scoring")
    rows = read_csv(file)
    outcomes = {int(r["bout_id"]): r["winner"] for r in read_csv(ARCHIVE / "external_outcomes.csv")}
    assert set(outcomes) == {int(r["bout_id"]) for r in rows} and len(rows) == 304
    assert all(outcomes[int(r["bout_id"])] in (r["a"], r["b"]) for r in rows)
    y = np.array([int(outcomes[int(r["bout_id"])] == r["a"]) for r in rows])
    days = np.array([r["day"] for r in rows])
    names = [k for k in rows[0] if k not in {"bout_id", "day", "a", "b"}]
    p = {k: np.array([float(r[k]) for r in rows]) for k in names if ":" not in k}
    assert score(y, p["stock_base"])["correct"] == 182
    assert score(y, p["stock_composites"])["correct"] == 187
    results = {
        "standalone": report(y, p, days, "stock_base"),
        "market": {},
        "coverage": {"standalone": len(rows)},
    }
    for venue in VENUES:
        indices = [i for i, r in enumerate(rows) if r.get(f"{venue}:raw_market", "")]
        results["coverage"][venue] = len(indices)
        if not indices:
            continue
        market = {
            k.split(":", 1)[1]: np.array([float(rows[i][k]) for i in indices])
            for k in names
            if k.startswith(f"{venue}:")
        }
        results["market"][venue] = report(y[indices], market, days[indices], "raw_market")
    save_json(run / "external_results.json", results)
    print("Scored sealed forecasts against the held outcomes", results["coverage"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = dict(
        lock=lock, historical=historical, predict=sealed_forecasts, score=score_external
    )
    parser.add_argument("action", choices=operations)
    parser.add_argument("--run", type=Path, default=HERE / "run")
    args = parser.parse_args()
    operations[args.action](args.run)


if __name__ == "__main__":
    main()
