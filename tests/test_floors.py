"""The floor: rounding, the no-floor rule, method routing, the recipe fit, and the score summary."""
import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nflforecast import floors as FL


class FloorTests(unittest.TestCase):
    def test_disp_rounds_half_up_and_clips_at_zero(self):
        self.assertEqual(list(FL.disp([2.4, 2.5, -3.0, 0.49])), [2.0, 3.0, 0.0, 0.0])

    def test_shown_hides_a_floor_below_one(self):
        self.assertIsNone(FL.shown(0))
        self.assertIsNone(FL.shown(float("nan")))
        self.assertIsNone(FL.shown(None))
        self.assertEqual(FL.shown(1.0), 1)
        self.assertEqual(FL.shown(42.0), 42)

    def test_normal_floor_is_mu_minus_point_6745_sd(self):
        # 100 - 0.6745 x 20 = 86.5 -> 87 (half up)
        self.assertEqual(float(FL.normal_floor(100, 20)), 87.0)
        self.assertEqual(float(FL.normal_floor(3, 10)), 0.0)

    def test_method_a_is_the_default_without_params(self):
        f = FL.floor_values("receptions", [5.0], [2.0], q25=[3.0], params={})
        self.assertEqual(float(f[0]), float(FL.normal_floor(5.0, 2.0)))

    def test_method_b_uses_q25_and_falls_back_to_a_where_it_is_missing(self):
        params = {"stats": {"rushing_yards": {"method": "b"}}}
        f = FL.floor_values("rushing_yards", [50.0, 50.0], [20.0, 20.0], q25=[31.4, np.nan], params=params)
        self.assertEqual(float(f[0]), 31.0)
        self.assertEqual(float(f[1]), float(FL.normal_floor(50.0, 20.0)))

    def test_recipe_average_plus_shift(self):
        params = {"stats": {"passing_yards": {"method": "recipe", "coef": [10.0, 0.5, -1.0], "shift": -2.0}}}
        # f1 = 10 + 0.5 x 200 - 30 = 80. q25 = 100. average 90. shift -2 -> 88
        f = FL.floor_values("passing_yards", [200.0], [30.0], q25=[100.0], params=params)
        self.assertEqual(float(f[0]), 88.0)

    def test_fit_recipe_covers_about_three_in_four(self):
        rng = np.random.default_rng(7)
        n = 3000
        mu = rng.uniform(20, 80, n)
        sd = mu * 0.4
        actual = mu + rng.normal(0, 1, n) * sd
        d = pd.DataFrame({"mu": mu, "sd": sd, "actual": actual, "q25": mu - 0.6745 * sd})
        fit = FL.fit_recipe(d)
        f = FL.recipe_raw(fit["coef"], fit["shift"], d.mu, d.sd, d.q25)
        self.assertAlmostEqual(float((d.actual >= f).mean()), 0.75, delta=0.03)

    def test_score_counts_a_floor_of_zero_as_no_floor_not_a_hit(self):
        d = pd.DataFrame({"actual": [0.0, 5.0, 2.0, 9.0]})
        s = FL.score(d, [0, 5, 3, 4])
        self.assertEqual(s["n"], 4)
        self.assertEqual(s["n_shown"], 3)           # the floor of 0 is not shown
        self.assertAlmostEqual(s["hit_shown"], 2 / 3)   # 5>=5 and 9>=4 hit, 2<3 misses
        self.assertAlmostEqual(s["share_none"], 0.25)
        self.assertAlmostEqual(s["avg_floor"], 4.0)

    def test_pinball_is_asymmetric_at_point_25(self):
        # actual above the floor costs 0.25 per unit, below costs 0.75 per unit
        self.assertAlmostEqual(float(FL.pinball(10, 6)), 1.0)
        self.assertAlmostEqual(float(FL.pinball(6, 10)), 3.0)

    def test_forward_floors_use_earlier_weeks_only(self):
        rng = np.random.default_rng(3)
        rows = []
        for w in range(1, 6):
            mu = rng.uniform(10, 60, 40)
            rows.append(pd.DataFrame({"week": w, "stat": "receiving_yards", "mu": mu, "sd": mu * 0.5,
                                      "q25": mu * 0.55, "actual": mu * rng.uniform(0.4, 1.6, 40)}))
        df = pd.concat(rows, ignore_index=True)
        out = FL.forward_floors(df, {"receiving_yards": "recipe"}, min_rows=50)
        wk1 = out[out.week == 1]
        self.assertTrue((wk1.f_new == wk1.f_old).all())      # no earlier rows: falls back to (a)
        wk5 = out[out.week == 5]
        self.assertFalse((wk5.f_new == wk5.f_old).all())     # fitted on weeks 1-4


if __name__ == "__main__":
    unittest.main()


class GradeSectionTests(unittest.TestCase):
    def test_floor_section_table_and_last_four_weeks(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import grade_week as W
        rng = np.random.default_rng(5)
        rows = []
        for w in range(1, 8):
            for stat in FL.STATS:
                mu = rng.uniform(5, 60, 40)
                rows.append(pd.DataFrame({"week": w, "stat": stat, "mu": mu, "sd": mu * 0.5, "q25": mu * 0.6,
                                          "actual": mu * rng.uniform(0.3, 1.7, 40)}))
        md = W.floor_section(2026, 7, pd.concat(rows, ignore_index=True))
        self.assertIn("## Floor (reached at least 3 games in 4)", md)
        self.assertIn("| Stat | Rows | Floors shown | Hit rate | No floor | Loss old | Loss new | Change |", md)
        self.assertIn("### Hit rate on shown floors, last 4 weeks", md)
        self.assertIn("| Stat | Wk 4 | Wk 5 | Wk 6 | Wk 7 | 4 weeks |", md)
        for label in ("completions", "passing yards", "receiving yards", "receptions", "rushing yards"):
            self.assertIn(f"| {label} |", md)
        self.assertIn("Do not read one week as a trend.", md)

    def test_floor_section_without_rows_says_so(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import grade_week as W
        self.assertIn("No graded rows", W.floor_section(2026, 7, pd.DataFrame()))
