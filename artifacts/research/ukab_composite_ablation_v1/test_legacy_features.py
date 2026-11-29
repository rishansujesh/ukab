"""Checks for the restored heuristic formulas and cutoff behavior."""

import unittest
from datetime import date

from ablation import CUTOFF  # imports the archived cutoff-aware feature module
from legacy_features import fighter_fields, legacy_features


class LegacyHeuristicsTest(unittest.TestCase):
    def test_original_formula_scales_and_rounding(self):
        fields = fighter_fields(
            15,
            own=[30, 60, 2, 3, 6, 1],
            opponent=[15, 60, 1, 2, 8, 0],
        )
        self.assertEqual(fields["striking_composite_v1"], 64.5)
        self.assertEqual(fields["offensive_grappling_composite_v1"], 29.0)
        self.assertEqual(fields["defensive_grappling_composite_v1"], 73.0)

    def test_cutoff_and_mirroring(self):
        old = date(2026, 4, 22)
        history = (
            [{"day": old, "id": 4, "a": 1, "b": 2, "rounds": 3, "seconds": 300}],
            [
                {
                    "bout_id": 4,
                    "fighter_id": 1,
                    "sig_str_landed": 30,
                    "sig_str_attempted": 60,
                    "kd": 2,
                    "td_landed": 3,
                    "td_attempted": 6,
                    "sub_attempts": 1,
                },
                {
                    "bout_id": 4,
                    "fighter_id": 2,
                    "sig_str_landed": 15,
                    "sig_str_attempted": 60,
                    "kd": 1,
                    "td_landed": 2,
                    "td_attempted": 8,
                    "sub_attempts": 0,
                },
            ],
            [],
            [
                {"id": 1, "reach_cm": 191, "stance": "Orthodox"},
                {"id": 2, "reach_cm": 182, "stance": "Southpaw"},
            ],
        )
        target = {"day": date(2026, 5, 5), "id": 9, "a": 1, "b": 2}
        p, q = legacy_features(history, [target], freeze=CUTOFF)[9]
        self.assertEqual(p["interactions_reach_diff_x_stance_open_flag"], 9)
        self.assertEqual(q["interactions_reach_diff_x_stance_open_flag"], -9)
        self.assertEqual(
            p["interactions_a_td_offense_x_b_td_defense"],
            q["interactions_b_td_offense_x_a_td_defense"],
        )
        for key in p:
            if key.startswith("composites_"):
                self.assertEqual(p[key], -q[key])
        same_date = dict(target, day=old)
        p, _ = legacy_features(history, [same_date])[9]
        self.assertEqual(p["composites_striking_composite_v1_diff"], 0)
        self.assertIsNone(p["interactions_reach_diff_x_stance_open_flag"])
        with self.assertRaises(ValueError):
            legacy_features(history, [target])


if __name__ == "__main__":
    unittest.main()
