from random import Random
import unittest

from core.behavior import Belief, Following
from core.cutin import HORIZON, ResponseFit

try:
    import pandas as pd
    import scipy
except ImportError:
    pd = None


class StyleResponseTests(unittest.TestCase):
    fit = ResponseFit(.21, .34, .67, .0175, .8)

    def test_extra_room_does_not_reward_a_longer_headway(self):
        state = Following(24., 24., 90.)
        old = [self.fit.command(state, h, 0.) for h in Belief().headways]
        self.assertGreater(old[1], old[0])
        free = self.fit.bias/(1+self.fit.speed_weight*.8**2)
        for h in Belief().headways:
            self.assertAlmostEqual(self.fit.command(state, h, 0., shortfall_only=True), free)

    def test_equal_speeds_tight_gap_and_weighted_response(self):
        state = Following(27., 27., 31.)
        belief = Belief(weights=(.2, .3, .5))
        def speed(b):
            return self.fit.speed(state, b, -.3, shortfall_only=True, interaction_scale=.4)
        short, middle, long = [speed(Belief((h,), (1.,))) for h in belief.headways]
        self.assertGreater(short, middle)
        self.assertGreater(middle, long)
        self.assertAlmostEqual(speed(belief), .2*short+.3*middle+.5*long)
        self.assertGreater(speed(Belief(weights=(.8,.1,.1))), speed(belief))

    def test_response_scale_preserves_motion_and_speed_bounds(self):
        state = Following(25., 31., 60.)
        carry = self.fit.speed(state, Belief(), -1., shortfall_only=True, interaction_scale=0.)
        self.assertAlmostEqual(carry, 25.-.8*.34)
        almost_stopped = Following(.1, 0., 1.)
        for k in (0., .2, 1.):
            v = self.fit.speed(almost_stopped, Belief(), -8., shortfall_only=True, interaction_scale=k)
            self.assertAlmostEqual(v, 0.)
        for k in (-.1, float("nan"), 1.1):
            with self.assertRaises(ValueError):
                self.fit.speed(state, Belief(), 0., interaction_scale=k)

    def test_random_order_and_minimum_of_original_cost_with_shortfall(self):
        rng = Random(127)
        for _ in range(1000):
            state = Following(rng.uniform(0., 40.), rng.uniform(0., 40.), rng.uniform(.05, 120.))
            fit = ResponseFit(rng.uniform(-2., 2.), rng.random(), rng.random(), rng.random(),
                              rng.uniform(0., 1.5))
            hist, lead, scale = rng.uniform(-6., 3.), rng.uniform(-4., 2.), rng.random()
            d = HORIZON-fit.delay
            prev = float("inf")
            for h in Belief().headways:
                value = fit.speed(state, Belief((h,), (1.,)), hist, lead,
                                  shortfall_only=True, interaction_scale=scale)
                self.assertLessEqual(value, prev+1.e-10)
                self.assertGreaterEqual(value, max(0., state.speed-4*d)-1.e-10)
                self.assertLessEqual(value, state.speed+2*d+1.e-10)
                prev = value
                a = fit.command(state, h, hist, lead, shortfall_only=True)

                def cost(x):
                    v = state.speed+d*x
                    delta = state.lead_speed+lead*HORIZON-v
                    gap = (state.gap+(state.lead_speed-state.speed)*HORIZON
                           +.5*lead*HORIZON**2-.5*d*d*x)
                    return ((x-fit.bias-fit.persistence*hist)**2+fit.speed_weight*delta**2
                            +fit.gap_weight*max(0., 2.+h*v-gap)**2)

                for x in (max(-4., -state.speed/d, a-.001), min(2., a+.001)):
                    self.assertLessEqual(cost(a), cost(x)+1.e-9)


@unittest.skipIf(pd is None, "requires pandas and scipy")
class VideoTests(unittest.TestCase):
    def test_held_labels_and_conditional_speeds(self):
        from tools.chapter2.style_response import conditional, leave_video_out, STRICT_RESPONSES
        fit = StyleResponseTests.fit
        prior = Belief()
        records = []
        for video in (1, 2, 3):
            for rear, gap in enumerate((15., 30., 60.)):
                state = Following(25., 22.+rear, gap)
                old = [fit.speed(state, Belief((h,), (1.,)), -.5) for h in prior.headways]
                records.append(dict(video=video, rear=rear, leader=42, length=4.8, frame=20,
                                    cv=25., lead_speed=state.lead_speed, gap=gap, target=24.6,
                                    accel=-.5, recent=-.1, short=.3, middle=.2, long=.5,
                                    **dict(zip(STRICT_RESPONSES, old))))
        data = conditional(pd.DataFrame(records), fit, prior)
        expected, folds = leave_video_out(data, prior)
        held = data.video.eq(1)
        data.loc[held, "target"] = 38.
        actual, other = leave_video_out(data, prior)
        self.assertEqual(folds[0], other[0])
        pd.testing.assert_frame_equal(expected.loc[held].drop(columns="target"),
                                      actual.loc[held].drop(columns="target"))
        for r in actual.loc[held].itertuples():
            speed = fit.speed(Following(r.cv, r.lead_speed, r.gap), Belief(weights=(.3,.2,.5)),
                              r.recent/.54, shortfall_only=True, interaction_scale=folds[0]["revised"])
            self.assertAlmostEqual(speed, r.revised)
