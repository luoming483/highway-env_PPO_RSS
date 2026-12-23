import random
import unittest

from core.behavior import Belief, Following, group_headways, infer
from tools.chapter2.confidence import CALIBRATED, NOISE_1, NOISE_1_5, THREE_SECONDS, estimate


class ConfidenceTests(unittest.TestCase):
    def test_unchanged_update_and_five_second_boundary(self):
        sample = (Following(23., 22., 31.), -.15)
        past = [(Following(30., 19., 10.), -4.)] * 6
        window = [sample] * 10
        expected = infer(window, CALIBRATED.prior, CALIBRATED.sigma,
                         free_speeds=CALIBRATED.free_speeds)
        self.assertEqual(estimate(past + window), expected)
        self.assertNotEqual(estimate(past + window[:-1]), expected)
        for p, q in zip(estimate([]).weights, CALIBRATED.prior.weights, strict=True):
            self.assertAlmostEqual(p, q)
        self.assertEqual(group_headways(estimate([])).weights, (.25, .5, .25))
        self.assertEqual(infer([]), Belief())

    def test_fixed_sensitivity_settings_only_use_their_own_window(self):
        h = [(Following(22., 21., 30.), i/10.) for i in range(15)]
        for cfg, length in ((THREE_SECONDS, 6), (NOISE_1, 10), (NOISE_1_5, 10)):
            self.assertEqual(estimate(iter(h), parameters=cfg), infer(h[-length:], **cfg.arguments()))

    def test_more_space_shifts_probability_towards_longer_headways(self):
        def probabilities(gap):
            return group_headways(estimate([(Following(22., 22., gap), 0.)]*10)).weights
        tight, open_road = probabilities(20.), probabilities(60.)
        self.assertGreater(tight[0], open_road[0])
        self.assertGreater(open_road[2], tight[2])
        self.assertGreater(open_road[2], .95)  # No artificial confidence ceiling.

    def test_random_windows_preserve_mass_and_class_boundaries(self):
        rng = random.Random(73102)
        for _ in range(1000):
            history = [(Following(rng.uniform(0., 40.), rng.uniform(0., 40.), rng.uniform(.1, 90.)),
                        rng.uniform(-5., 2.)) for _ in range(rng.randrange(17))]
            b = estimate(history)
            self.assertTrue(all(p > 0. for p in b.weights))
            self.assertAlmostEqual(sum(b.weights), 1.)
            self.assertTrue(min(b.headways)-1.e-12 <= b.mean <= max(b.headways)+1.e-12)
            grouped = group_headways(b)
            for i, value in enumerate(grouped.weights):
                self.assertAlmostEqual(value, sum(b.weights[2*i:2*i+2]))

    def test_linear_mismatch_no_longer_causes_many_confident_errors(self):
        try:
            from tools.chapter2 import headway_grid as grid
        except ModuleNotFoundError as exc:
            if exc.name in {"numpy", "pandas", "scipy"}:
                self.skipTest(str(exc))
            raise
        truth, history = grid.sample_data(600, 73510, linear=True)
        weights = grid.posterior(history, **CALIBRATED.arguments())
        for row, h in zip(weights, history, strict=True):
            self.assertEqual(tuple(row), estimate(h).weights)
        stats = grid.scores(grid.classification(truth, weights, CALIBRATED.prior))
        self.assertGreater(stats["high_n"], 20)
        self.assertLess(stats["high_confidence"] - stats["high_accuracy"], .05)
        self.assertGreaterEqual(stats["coverage85"], .85)
        self.assertGreater(stats["accuracy"], .70)
