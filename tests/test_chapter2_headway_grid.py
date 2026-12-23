import random
import unittest

from core.behavior import Belief, Following, group_headways, headway_boundaries

try:
    import numpy as np
    import pandas as pd
    import scipy
except ImportError:
    pd = None


class GroupingTests(unittest.TestCase):
    def test_original_grid_and_exact_midpoints(self):
        original = Belief(weights=(.4, .4, .2))
        self.assertEqual(group_headways(original), original)
        self.assertEqual(headway_boundaries(original.headways), (1., 1.65))
        points = Belief((1., 1.0001, 1.65, 1.6501), (.1, .2, .3, .4))
        self.assertEqual(group_headways(points).weights, (.1, .5, .4))
        for bad in ((), (.7, .7), (1., .8), (0., 2.), (float("nan"), 1.)):
            with self.assertRaises(ValueError):
                group_headways(original, bad)

    def test_no_mass_discarded_or_spurious_classes(self):
        rng = random.Random(261219)
        for _ in range(1000):
            p = [rng.random() for _ in range(6)]
            belief = Belief((.7, .95, 1.15, 1.45, 1.8, 2.1), tuple(x/sum(p) for x in p))
            grouped = group_headways(belief)
            self.assertAlmostEqual(sum(grouped.weights), 1.)
            for i, value in enumerate(grouped.weights):
                self.assertAlmostEqual(value, sum(belief.weights[2*i:2*i+2]))
        self.assertEqual(group_headways(Belief((1.3,), (1.,))).weights, (0., 1., 0.))


@unittest.skipIf(pd is None, "requires pandas and scipy")
class GridStudyTests(unittest.TestCase):
    def test_probability_score_uses_common_class_boundaries(self):
        from tools.chapter2.headway_grid import classification, scores, GRIDS
        prior = Belief(GRIDS["six"], (1./6,)*6)
        truth = [1., 1.65, 2.]
        p = np.array([[.45, .55, 0., 0., 0., 0.], [0., 0., .5, .5, 0., 0.],
                      [0., 0., 0., 0., .25, .75]])
        values = scores(classification(truth, p, prior))
        self.assertEqual(values["accuracy"], 1.)
        self.assertEqual(values["coverage85"], 1.)
        self.assertEqual(values["brier"], 0.)
        self.assertEqual(values["calibration_error"], 0.)
        wrong = classification(truth, p[::-1], prior)
        self.assertEqual(list(wrong.brier), [2., 0., 2.])

    def test_stability_requires_same_pair_and_consecutive_windows(self):
        from tools.chapter2.headway_grid import consistency
        data = pd.DataFrame(dict(vehicle=[1, 1, 1, 1, 2], leader=[3, 3, 4, 4, 4],
                                 frame=[0, 82, 164, 328, 410], short=[1, 0, 1, 0, 1],
                                 middle=[0, 1, 0, 1, 0], long=0., estimate=1.3,
                                 posterior=20., observed=19.))
        result = consistency(data)
        self.assertEqual(result["pairs"], 1)
        self.assertEqual(result["confident_flips"], 1)

    def test_real_future_speed_cannot_change_posterior_or_estimate(self):
        from tools.chapter2.headway_grid import fit_prior, follow, conditional_speeds, GRIDS
        states = [Following(21., 22., 26.), Following(19., 20., 36.)]
        history = [((s, .1), (s, .3)) for s in states]
        prior = fit_prior(history, GRIDS["six"])
        speeds = conditional_speeds(states, {"six": prior})
        rows = pd.DataFrame(dict(vehicle=[1, 2], leader=3, frame=60, observed=[21., 20.]))
        first = follow(rows, history, speeds, prior, .75)
        second = follow(rows.assign(observed=[0., 35.]), history, speeds, prior, .75)
        pd.testing.assert_frame_equal(first.drop(columns="observed"), second.drop(columns="observed"))

    def test_synthetic_conditions_are_paired_across_models(self):
        from tools.chapter2.synthetic_following import synthetic
        for a, b in zip(synthetic(10, 123), synthetic(10, 123, linear=True), strict=True):
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[3][0][0], b[3][0][0])
            self.assertEqual([x[2] for x in a[3]], [x[2] for x in b[3]])
            self.assertNotEqual(a[1], b[1])
