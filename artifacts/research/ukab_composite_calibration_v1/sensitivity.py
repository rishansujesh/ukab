"""Retrospective fixed-weight check of every calibration treatment."""

import numpy as np
from calibrate import ARCHIVE, METHODS, load_csv, metric, paired_bootstrap
from mix import HERE, market, rows, verify, write_json


def main():
    verify()
    source = {int(r["bout_id"]): r for r in load_csv(HERE / "confirm_rolling.csv")}
    result = {}
    for venue in market.VENUES:
        all_rows = rows(venue, "sigmoid")
        result[venue] = {}
        for period, cohort in (
            ("2025", [r for r in all_rows if r["day"] < "2026"]),
            ("2026", [r for r in all_rows if r["day"] >= "2026"]),
            ("all", all_rows),
        ):
            y = np.asarray([r["winner_a"] for r in cohort])
            m = np.asarray([r["market"] for r in cohort])
            out = {"market": metric(y, m)}
            for method in METHODS:
                p = np.asarray([float(source[r["id"]][method]) for r in cohort])
                for w in (0.1, 0.25):
                    blend = m + w * (p - m)
                    out[f"{method}:{w}"] = metric(y, blend)
            result[venue][period] = out
    write_json(HERE / "exploratory_calibration_blend_sensitivity.json", result)

    # Apply the same two probability rules to the unchanged challenger's saved
    # raw forecasts. This separates the calibration gain from the feature change.
    old = load_csv(ARCHIVE / "external_predictions_before_labels.csv")
    winners = {r["bout_id"]: r["winner"] for r in load_csv(ARCHIVE / "external_outcomes.csv")}
    target = np.asarray([int(r["fighter_a"] == winners[r["bout_id"]]) for r in old])
    prob = np.asarray([float(r["challenger_raw"]) for r in old])
    rows2 = {r["bout_id"]: r for r in load_csv(HERE / "external_predictions.csv")}
    shrink = 0.5 + 0.9 * (prob - 0.5)
    comp = np.asarray([float(rows2[r["bout_id"]]["fixed_shrink_10"]) for r in old])
    baseline = {
        "unchanged_raw": metric(target, prob),
        "unchanged_fixed_shrink_10": metric(target, shrink),
        "composites_fixed_shrink_10": metric(target, comp),
        "paired_95_intervals_comp_minus_unchanged_fixed": paired_bootstrap(
            target, comp, shrink, [r["event_date"] for r in old]
        ),
    }
    write_json(HERE / "unchanged_baseline_diagnostic.json", baseline)
    print("Same-calibration newer reference", baseline)
    for venue, p in result.items():
        k = p["2026"]
        print(venue, sorted(k.items(), key=lambda x: x[1]["log_loss"])[:5])


if __name__ == "__main__":
    main()
