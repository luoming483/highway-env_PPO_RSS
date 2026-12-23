import math
from random import Random
from types import SimpleNamespace
import unittest

from core.behavior import Belief, Following
from core.cutin import HORIZON, ResponseFit, sustained_deceleration

try:
    import pandas as pd
    import scipy
except ImportError:
    pd = None


class DelayTests(unittest.TestCase):
    def test_only_shared_deceleration_continues(self):
        self.assertEqual(sustained_deceleration(-1., -.4, -.7), -.4)
        for other in (0., .1):
            self.assertEqual(sustained_deceleration(-1., other, -.7), 0.)
        with self.assertRaises(ValueError):
            sustained_deceleration(-.3, math.nan, -.1)

    def test_speed_and_spacing_through_both_intervals(self):
        fit = ResponseFit(0., 0., 0., .5, .8)
        state = Following(24., 24., 25.)
        # First 0.8 s: rear loses 0.8 m/s and travels 0.32 m less than coasting.
        # Second 0.8 s: gained spacing is another 0.64 m before response.
        desired = 2.+1.3*23.2
        deficit = desired-(25.+.32+.64)
        k = .5*.8**2+1.3*.8
        command = -.5*k*deficit/(1+.5*k*k)
        self.assertAlmostEqual(fit.command(state, 1.3, 0., shortfall_only=True, delay_accel=-1.), command)
        self.assertAlmostEqual(fit.speed(state, Belief((1.3,), (1.,)), 0., delay_accel=-1.,
                                         shortfall_only=True), 23.2+.8*command)
        self.assertAlmostEqual(fit.speed(state, Belief(), 0., interaction_scale=0., delay_accel=-1.), 23.2)

    def test_zero_delay_and_low_speed(self):
        fit = ResponseFit(0., 0., .3, .1, 0.)
        state = Following(.1, 0., 1.)
        self.assertEqual(fit.speed(state, Belief(), 0., delay_accel=-2.), fit.speed(state, Belief(), 0.))
        fit = ResponseFit(0., .5, 1., 1., .8)
        self.assertAlmostEqual(fit.speed(state, Belief(), -2., delay_accel=-5.), 0.)
        with self.assertRaises(ValueError):
            fit.speed(state, Belief(), 0., delay_accel=math.inf)

    def test_random_bounds_and_style_order(self):
        rng = Random(1208)
        for _ in range(1000):
            state = Following(rng.uniform(0., 40.), rng.uniform(0., 40.), rng.uniform(.01, 120.))
            fit = ResponseFit(.21, .34, .67, .0175, rng.uniform(0., HORIZON-.01))
            prior = Belief()
            lead, hist = rng.uniform(-4., 2.), rng.uniform(-6., 3.)
            scale, pre = rng.random(), rng.uniform(-6., 0.)
            options = dict(delay_accel=pre, shortfall_only=True, interaction_scale=scale)
            speeds = [fit.speed(state, Belief((h,), (1.,)), hist, lead, **options) for h in prior.headways]
            self.assertGreaterEqual(speeds[0]+1e-9, speeds[1])
            self.assertGreaterEqual(speeds[1]+1e-9, speeds[2])
            self.assertGreaterEqual(min(speeds), max(0., state.speed-4*HORIZON)-1e-9)
            self.assertLessEqual(max(speeds), state.speed+2*(HORIZON-fit.delay)+1e-9)
            self.assertAlmostEqual(fit.speed(state, prior, hist, lead, **options), sum(speeds)/3)


@unittest.skipIf(pd is None, "requires pandas and scipy")
class InertiaReplayTests(unittest.TestCase):
    def test_history_omits_overlapping_interval(self):
        from tools.chapter2.inertia_response import intervals
        past = Following(25., 27., 35.)
        window = SimpleNamespace(history=((past, -.4), (past, -.7), (past, 100.)),
                                 current=Following(24.73, 27., 35.))
        observed = intervals(window, .54)
        self.assertAlmostEqual(observed["recent_accel"], -.5)
        self.assertAlmostEqual(sustained_deceleration(
            observed["earlier"], observed["previous"], observed["recent_accel"]), -.4)

    def test_style_strength_applies_to_shortfall_only(self):
        from tools.chapter2.inertia_response import response_models
        fit = ResponseFit(.2, .34, .67, .0175, .8)
        prior = Belief()
        models = response_models(fit, prior, "style")
        self.assertEqual(models[1], fit)
        for gap in (15., 100.):
            state = Following(27., 27., gap)
            delta = [new.command(state, h, 0., shortfall_only=True) -
                     fit.command(state, h, 0., shortfall_only=True)
                     for new, h in zip(models, prior.headways)]
            if gap == 15.:
                self.assertGreater(delta[0], 0.)
                self.assertLess(delta[2], 0.)
            else:
                self.assertEqual(delta, [0., 0., 0.])

    def test_no_held_out_labels_in_scale_or_controls(self):
        from tools.chapter2.inertia_response import METHODS, predict
        prior = Belief()
        fit = ResponseFit(.2, .34, .67, .0175, .8)
        events = [dict(video=v, rear=i, leader=20+i, frame=70, length=4.8, cv=26., target=26.-i*.2,
                       gap=15.+i*12., lead_speed=24.+i, earlier=-.4, previous=-.6,
                       recent_accel=-.5, lead_accel=0., short=.4, middle=.3, long=.3)
                  for v in range(3) for i in range(6)]
        data = pd.DataFrame(events)
        before, folds = predict(data, fit, prior, highway=True)
        held = data.video.eq(1)
        data.loc[held, "target"] = 39.
        after, logs = predict(data, fit, prior, highway=True)
        self.assertEqual([f for f in folds if f["video"] == 1], [f for f in logs if f["video"] == 1])
        pd.testing.assert_frame_equal(before.loc[held].drop(columns="target"), after.loc[held].drop(columns="target"))
        for method in METHODS:
            self.assertTrue((after[method+"_short"] >= after[method+"_middle"]-1e-9).all())
            self.assertTrue((after[method+"_middle"] >= after[method+"_long"]-1e-9).all())
        with self.assertRaises(ValueError):
            predict(data.loc[held], fit, prior, highway=True)
