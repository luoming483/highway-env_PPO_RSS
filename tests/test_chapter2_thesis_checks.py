import random
import unittest

try:
    import numpy as np
    import pandas as pd
    import scipy
except ImportError:
    pd = None


@unittest.skipIf(pd is None, "requires numpy, scipy and pandas")
class FollowReportTests(unittest.TestCase):
    def test_ablation_replaces_one_block(self):
        from tools.chapter2.thesis_checks import variants
        from tools.chapter2.confidence import CALIBRATED
        from dataclasses import replace
        from core.behavior import Belief
        old = replace(CALIBRATED, prior=Belief((.7, .95, 1.15, 1.45, 1.8, 2.1), (1/6,)*6))
        models = variants(dict(six=old, original=old))

        def blocks(p):
            return p.prior.headways, p.prior.weights, p.sigma, p.free_speeds

        for key in ("old_grid", "old_prior", "old_sigma", "common_speed", "cap34"):
            self.assertEqual(sum(a != b for a, b in zip(blocks(models[key]), blocks(CALIBRATED))), 1)
        self.assertEqual(max(models["cap34"].free_speeds), 34.)

    def test_rollout_matches_archived_speed_and_bounds(self):
        from tools.chapter2.thesis_checks import path, grid, Following
        rng = random.Random(121904)
        for _ in range(1000):
            state = Following(rng.uniform(0., 40.), rng.uniform(0., 40.), rng.uniform(.1, 120.))
            h = rng.uniform(.65, 2.25)
            x, v = np.array(path(state, h)).T
            self.assertEqual(len(x), 8)
            self.assertEqual(v[-1], grid.predict(state, h))
            self.assertTrue((np.diff(np.r_[0., x]) >= 0.).all())
            self.assertTrue(((0 <= v) & (v <= 40.)).all())
        self.assertEqual(path(Following(0., 0., .5), 2.), [(0., 0.)]*8)
