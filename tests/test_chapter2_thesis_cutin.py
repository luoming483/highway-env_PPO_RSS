import random
import unittest

from core.behavior import Belief, Following
from core.cutin import HORIZON, ResponseFit
from tools.chapter2.confidence import CALIBRATED

try:
    import numpy as np
    import pandas as pd
    from tools.chapter2 import thesis_cutin as study
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "pandas", "scipy"}:
        raise
    study = None


@unittest.skipIf(study is None, "requires chapter 2 analysis dependencies")
class ThesisCutinTests(unittest.TestCase):
    def setUp(self):
        self.fit = ResponseFit(.2, .34, .67, .0175, .8)
        self.history = [(Following(22., 22., 33.), .1)] * 10

    def predict(self, state, scale=1.):
        return study.predict_event(self.fit, state, self.history, -.1, .15, scale)

    def test_distinct_map_point_and_class_on_the_same_distribution(self):
        belief = Belief(CALIBRATED.prior.headways, (.18, .18, .34, .01, .19, .10))
        choices = study.controls(belief)
        self.assertEqual(tuple(choices), study.METHODS)
        self.assertEqual(choices["fixed"].mean, 1.3)
        self.assertEqual(choices["prior"], CALIBRATED.prior)
        self.assertEqual(choices["map_point"].mean, 1.01)
        self.assertEqual(choices["map_class"].mean, .7)
        self.assertEqual(choices["mean"].mean, belief.mean)
        self.assertEqual(choices["full"], belief)

    def test_current_gap_and_speed_boundaries_ignore_style(self):
        for gap, lead, bin_id, motion in ((20., 20., 0, "not_closing"),
                                          (20.01, 19., 1, "closing"),
                                          (33., 21., 1, "not_closing"),
                                          (33.01, 20., 2, "not_closing")):
            event = self.predict(Following(20., lead, gap))
            self.assertEqual(event["gap_group"], study.GAPS[bin_id])
            self.assertEqual(event["motion"], motion)
        with self.assertRaises(ValueError):
            self.predict(Following(0., 1., 20.))

    def test_zero_scale_removes_headway_effect(self):
        event = self.predict(Following(25., 19., 16.), scale=0.)
        self.assertEqual(event["conditional_speed_range"], 0.)
        self.assertEqual(event["speed_bound"], 0.)
        self.assertAlmostEqual(event["speed_shift"], 0.)
        for method in study.METHODS:
            self.assertAlmostEqual(event[method + "_speed"], event["full_speed"])

    def test_random_predictions_use_common_kinematics_and_preserve_mass(self):
        rng = random.Random(1209)
        for _ in range(256):
            state = Following(rng.uniform(.1, 40.), rng.uniform(0., 40.), rng.uniform(.1, 90.))
            e = self.predict(state, scale=rng.random())
            weights = [e[f"p{i}"] for i in range(6)]
            speeds = [e[f"speed{i}"] for i in range(6)]
            self.assertAlmostEqual(sum(weights), 1.)
            self.assertAlmostEqual(e["full_speed"], np.dot(weights, speeds))
            self.assertAlmostEqual(e["tv"], .5*np.abs(np.subtract(weights, CALIBRATED.prior.weights)).sum())
            self.assertLessEqual(e["speed_shift"], e["speed_bound"] + 1.e-9)
            for method in study.METHODS:
                dv = e[method + "_speed"] - state.speed
                self.assertAlmostEqual(e[method + "_mean_accel"] * HORIZON, dv)
                dx = state.speed * HORIZON + .5 * (HORIZON-self.fit.delay) * dv
                self.assertAlmostEqual(e[method + "_displacement"], dx)
                self.assertGreaterEqual(dx, 0.)

    def test_distance_label_rechecks_target_and_half_frame_alignment(self):
        for fps in (10, 25):
            t = np.arange(50) / fps
            pos = pd.Series(4. + 10.*t, index=pd.MultiIndex.from_product([[1], range(50)]))
            rows = pd.DataFrame(dict(vehicle=[1], frame=[4], observed=[10.]))
            dx = study.observed_distance(rows, pos, fps)
            self.assertAlmostEqual(dx[0], 16.)
            with self.assertRaises(AssertionError):
                study.observed_distance(rows.assign(observed=9.), pos, fps)

    def test_resampling_unit_differs_from_averaging_unit(self):
        errors = pd.DataFrame(dict(prior=[1., 1., 4.], full=[0., 0., 3.]))
        units = pd.Series([1, 1, 2])
        for equal, expected in ((True, 2.5), (False, 2.)):
            result = study.paired_mae(errors, units, equal_clusters=equal, draws=200)
            row = result.iloc[0]
            self.assertEqual(row.mae, expected)
            self.assertEqual(row.clusters, 2)
            self.assertEqual(row.delta_full_minus_model, -1.)
            self.assertEqual(row.low, row.high)
            self.assertEqual(row.low, -1.)
        single = study.paired_mae(errors, pd.Series([1]*3), equal_clusters=False)
        self.assertTrue(single.low.isna().all())
        self.assertTrue(single.high.isna().all())

    def test_strata_cover_each_event_exactly_once_in_joint_groups(self):
        data = pd.DataFrame([(g, m) for g in study.GAPS for m in study.MOTION],
                            columns=["gap_group", "motion"])
        groups = list(study.strata(data))
        self.assertEqual(len(groups), 12)
        joint = [part for g, m, part in groups if "all" not in (g, m)]
        pd.testing.assert_frame_equal(pd.concat(joint).sort_index(), data)
