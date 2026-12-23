import math
import random
import unittest
from unittest.mock import patch

import numpy as np

from core.behavior import Belief, Following, credible_belief, group_headways, infer
from core.cutin import US101_RESPONSE
from core.headway import SHARED, cruise_fraction, WINDOW
from simulation.planning import highway as hw
from simulation.planning.calibrated import calibration
from simulation.planning.world import measure
from tools.chapter2.select_headway import candidates
from tools.chapter3.run_experiment import cases


def scenario(seed):
    start = 50000 if seed < 100000 else 1010000
    return next(case for case in cases(40, start) if case[1] == seed)


def observing(history):
    states = [Following(s.adjacent.v, s.front.v, s.front.s-s.adjacent.s-hw.LENGTH)
              for t,s in history]
    return [(a, (b.speed-a.speed)/.5) for a,b in zip(states, states[1:])]


class UnifiedEstimatorTests(unittest.TestCase):
    def test_selection_and_early_window(self):
        profiles = dict(candidates())
        self.assertEqual(len(profiles), 88)
        self.assertEqual(SHARED, profiles["edge_0.70_0.10_0.20_balanced_40_vary"])
        self.assertEqual(SHARED.estimate([]), SHARED.prior)
        for model in profiles.values():
            self.assertEqual(group_headways(Belief(model.prior.headways,(1/6,)*6)), Belief())
        first = (Following(22., 23., 32.), -.2)
        self.assertEqual(SHARED.estimate([first]), infer([first], SHARED.prior, 1.15,
                                                        free_speeds=SHARED.free_speeds(first[0])))
        self.assertAlmostEqual(SHARED.error_scale((first, (first[0], .2))), math.hypot(.35, .4))
        self.assertAlmostEqual(cruise_fraction(Following(0., 0., 1.)), 0.)
        self.assertAlmostEqual(cruise_fraction(Following(28., 32., 62.)), 1.)

    def test_1000_random_windows_mass_prefix_and_rolling_limit(self):
        rng = random.Random(874302)
        for _ in range(1000):
            observations = [(Following(rng.uniform(0,38),rng.uniform(0,38),rng.uniform(.1,119)),
                             rng.uniform(-5,2)) for _ in range(rng.randint(1,16))]
            raw = SHARED.estimate(iter(observations))
            self.assertEqual(raw, SHARED.estimate(observations[-WINDOW:]))
            self.assertTrue(all(math.isfinite(p) and p > 0 for p in raw.weights))
            q = group_headways(raw)
            self.assertAlmostEqual(sum(q.weights), 1.)
            for j,p in enumerate(q.weights):
                self.assertAlmostEqual(p, sum(raw.weights[2*j:2*j+2]))
            keep = credible_belief(q)
            values = [q.weights[q.headways.index(h)] for h in keep.headways]
            self.assertGreaterEqual(sum(values), .85)
            self.assertLess(sum(values[:-1]), .85)
            self.assertTrue(set(keep.headways).issubset(Belief().headways))
            self.assertTrue(all(0 < f <= 40.00000001 for f in SHARED.free_speeds(observations[-1][0])))

    def test_equal_posteriors_for_every_prefix_and_reset(self):
        history = hw.warmup(*scenario(60008)[2:])
        game = hw.initialize(history[:1], hw.UNIFIED, calibration())
        for i,(t,s) in enumerate(history[1:],1):
            game.model.observe(t,s)
            observations = observing(history[:i+1])
            self.assertEqual(game.model.belief, SHARED.estimate(observations))
            self.assertEqual(game.support, credible_belief(SHARED.classes(observations)))
        game.model.observe(1.5, s)  # Missing intervals cannot be bridged.
        self.assertEqual(game.model.belief, SHARED.prior)
        game.model.observe(2., s._replace(front=s.adjacent))
        self.assertEqual(game.model.belief, SHARED.prior)
        self.assertEqual(game.model.acceleration, 0.)
        self.assertFalse(game.model.history)

    def test_group_before_threshold_and_use_representative_onsets(self):
        history = hw.warmup(*scenario(70002)[2:])
        game = hw.initialize(history, hw.UNIFIED, calibration())
        game.model.belief = Belief(SHARED.prior.headways, (.26,.25,.20,.19,.06,.04))
        self.assertEqual(game.support.headways, (.7,1.3))
        scene = history[-1][1]
        ego = hw.coast(scene.ego)
        y,dy,_ = hw.Lateral(0.).at(hw.T)
        box = hw.envelope(y,dy,ego.v)
        intrusion = hw.T[np.flatnonzero(box.active(hw.TARGET))[0]]
        with patch.object(hw, "follower", wraps=hw.follower) as solver:
            game.responses(scene.adjacent, ego, box, 1.5, .4)
        self.assertEqual([(c.kwargs["headway"], c.kwargs["onset_s"]) for c in solver.call_args_list],
                         [(.7, intrusion), (1.3, .4)])
        self.assertGreater(intrusion, .4)

    def test_shared_estimator_changes_intent_without_replacing_frozen_baseline(self):
        case = scenario(60008)
        history = hw.warmup(*case[2:])
        self.assertNotIn(hw.UNIFIED, hw.METHODS)
        decisions = {}
        for method in (hw.OURS, hw.UNIFIED, hw.WITH_CAUSAL_RESPONSE):
            logs = []
            result, rows = hw.run(history, case[-1], method, calibration(), plan_log=logs)
            decisions[method] = logs[0]
            self.assertTrue(measure(rows, subdivisions=20).safe)
            self.assertEqual(result["status"], "finished")
            self.assertTrue(result["completed"])
            self.assertEqual(result["support0"],len(logs[0][2].headways))
        self.assertEqual(decisions[hw.OURS][2].headways, (1.3,.7))
        self.assertEqual(decisions[hw.OURS][3], "KEEP")
        self.assertEqual(decisions[hw.UNIFIED][2].headways, (1.3,2.))
        self.assertEqual(decisions[hw.UNIFIED][3:6], ("LEFT",-1,1.))
        self.assertEqual(decisions[hw.UNIFIED][1], decisions[hw.WITH_CAUSAL_RESPONSE][1])
        self.assertIs(hw.initialize(history,hw.WITH_CAUSAL_RESPONSE,calibration()).model.fit,
                      US101_RESPONSE)
        self.assertNotEqual(hw.initialize(history,hw.UNIFIED,calibration()).model.fit, US101_RESPONSE)

    def test_invalid_root_step_retries_without_resampling_the_scene(self):
        case = scenario(1020032)
        a = hw.warmup(*case[2:])
        self.assertEqual(a, hw.warmup(*case[2:]))
        rear, front = a[-1][1].adjacent, a[-1][1].front
        self.assertAlmostEqual(rear.v, case[2], places=6)
        self.assertAlmostEqual(front.s-rear.s-hw.LENGTH, case[6], places=6)
        self.assertEqual(len(a), 9)
