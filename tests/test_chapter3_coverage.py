"""Posterior aggregation is the only intervention in the coverage study."""
from unittest import TestCase

import numpy as np

from core import Maneuver
from core.behavior import Belief, credible_belief
from simulation.planning.calibrated import calibration
from simulation.planning.highway import FIXED, OURS, PRIOR, initialize, run, warmup
from tools.chapter3.coverage_study import COVERAGES, map_headway, mean_headway, rule
from tools.chapter3.run_experiment import cases, controlled


class CoverageTests(TestCase):
    def test_mean_uses_full_distribution_and_map_has_stable_ties(self):
        b = Belief(weights=(.3, .6, .1))
        self.assertEqual(map_headway(b), Belief((1.3,), (1.,)))
        self.assertAlmostEqual(mean_headway(b).headways[0], 1.19)
        self.assertEqual(map_headway(Belief(weights=(.5, .5, 0.))).headways, (.7,))
        self.assertEqual(rule("c85")(b).headways, (1.3, .7))
        self.assertEqual(rule("c95")(b).headways, (1.3, .7, 2.))
        with self.assertRaises(ValueError):
            rule("c0")

    def test_random_nested_sets_and_mass(self):
        rng = np.random.default_rng(208)
        for p in rng.dirichlet([.4]*3, size=500):
            b = Belief(weights=tuple(p))
            prev = map_headway(b).headways
            self.assertEqual(rule("c85")(b), credible_belief(b))
            for percent in COVERAGES:
                result = rule(f"c{percent}")(b)
                self.assertEqual(result.headways[:len(prev)], prev)
                prev = result.headways
                masses = [p[b.headways.index(h)] for h in prev]
                self.assertGreaterEqual(sum(masses)+1e-14, percent/100)
                if percent != 100:
                    self.assertLess(sum(masses[:-1]), percent/100)
                self.assertAlmostEqual(sum(result.weights), 1.)
            self.assertEqual(len(prev), 3)
            self.assertAlmostEqual(mean_headway(b).headways[0], np.dot(p, b.headways))

    def test_seed_60008_more_responses_change_first_intent(self):
        case = next(c for c in cases(40, 50000) if c[1] == 60008)
        history = warmup(*case[2:])
        models = [initialize(history, OURS, calibration(), support_rule=rule(k))
                  for k in ("map", "mean", "c85")]
        top, avg, multi = models
        self.assertEqual(top.model.belief, multi.model.belief)
        self.assertEqual(top.support.headways, (1.3,))
        self.assertEqual(multi.support.headways, (1.3, .7))
        self.assertEqual(avg.support.headways, (top.model.belief.mean,))
        self.assertEqual(top.plan(history[-1][1], 0.)[0].maneuver, Maneuver.LEFT)
        self.assertEqual(multi.plan(history[-1][1], 0.)[0].maneuver, Maneuver.KEEP)
        for method in (FIXED, PRIOR):
            with self.assertRaises(ValueError):
                initialize(history, method, calibration(), support_rule=map_headway)

    def test_online_updates_and_unchanged_default(self):
        hist = controlled(13., 3.1, 1.6)
        expected, trajectory = run(hist, 1.6, OURS, calibration())
        for name in ("c85", "mean", "map", "c100"):
            log = []
            result, rows = run(hist, 1.6, OURS, calibration(), support_rule=rule(name), plan_log=log)
            self.assertTrue(result["completed"] and result["safe"])
            self.assertNotEqual(log[0][1], log[1][1])
            for _, posterior, active, *_ in log:
                self.assertEqual(active, rule(name)(posterior))
            if name == "c85":
                self.assertEqual(result, expected)
                np.testing.assert_array_equal(rows, trajectory)

    def test_interrupted_mean_trajectory_is_not_a_success(self):
        case = next(c for c in cases(40, 210000) if c[1] == 240024)
        hist = warmup(*case[2:])
        events = []
        mean, _ = run(hist, case[-1], OURS, calibration(), support_rule=mean_headway, events=events)
        self.assertEqual(mean["status"], "no_verified_path")
        self.assertEqual(mean["time"], 2.5)
        self.assertFalse(mean["completed"])
        self.assertTrue(events[-1]["abort"])
        self.assertFalse(events[-1]["path_verified"])
        multi, _ = run(hist, case[-1], OURS, calibration(), support_rule=rule("c85"))
        self.assertEqual(multi["order"], "after")
        self.assertTrue(multi["safe"] and multi["completed"])
