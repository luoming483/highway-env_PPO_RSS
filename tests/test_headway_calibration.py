from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.behavior import Belief, Following, credible_belief, group_headways, idm, infer
from core.headway import RECALIBRATED_MODEL as MODEL, SHARED, WINDOW
from simulation.planning import highway as hw
from simulation.planning.calibrated import calibration
from simulation.planning.world import measure
from tools.chapter2 import check_calibration as check, headway_grid as grid
from tools.chapter2.unified_validation import archived_model
from tools.chapter3.run_experiment import cases


class HeadwayCalibrationTests(unittest.TestCase):
    def test_fixed_grid_and_likelihood_by_hand(self):
        nodes = (.70, .90, 1.10, 1.45, 1.85, 2.05)
        self.assertEqual(MODEL.prior.headways, nodes)
        self.assertEqual(SHARED.prior.weights, (.15, .15, .175, .175, .175, .175))
        for model in check.profiles().values():
            self.assertEqual(model.prior.headways, nodes)
        self.assertEqual(MODEL.estimate([]), MODEL.prior)
        np.testing.assert_allclose(MODEL.classes([]).weights, np.array([7, 18, 22])/47)
        history = ((Following(18., 16., 35.), -.3), (Following(17.85, 17., 34.), .1))
        self.assertEqual(MODEL.error_scale(history[:1]), 1.15)
        variance = .10**2 + 1.7*.4**2
        self.assertAlmostEqual(MODEL.error_scale(history)**2, variance)
        # At this speed the cruise adjustment is zero. Calculate every
        # likelihood independently of the estimator and its IDM implementation.
        masses = []
        for h, prior, speed, b in zip(nodes, (4,3,7,11,11,11), (30,32,40,40,30,30),
                                      (1.5,5,6,2,2,2.5), strict=True):
            mass = prior
            for state, measured in history:
                v = state.speed
                gap = 2 + v*h + v*(v-state.lead_speed)/(2*math.sqrt(1.5*b))
                expected = 1.5*(1-(v/speed)**4-(gap/state.gap)**2)
                mass *= math.exp(-.5*(measured-expected)**2/variance)
            masses.append(mass)
        np.testing.assert_allclose(MODEL.estimate(history).weights, np.array(masses)/sum(masses),
                                   rtol=1.e-12, atol=0.)

    def test_invalid_coefficients_and_archive_compatibility(self):
        for key, value in (("speed", (30.,)), ("braking", (2.,)*5),
                           ("braking", (0.,)*6), ("speed", (math.inf,)*6),
                           ("variation_weight", math.nan), ("cruise_limit", 27.)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(MODEL, **{key: value})
        for b in (0., -1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                idm(Following(20., 20., 35.), 1., braking=b)
            with self.assertRaises(ValueError):
                infer([], braking=(b,)*3)
        saved = json.loads(json.dumps(asdict(MODEL)))
        self.assertEqual(archived_model(saved), MODEL)
        old = {k: v for k,v in asdict(SHARED).items() if k in ("prior", "speed", "sigma")}
        self.assertEqual(archived_model(old), SHARED)

    def test_holdout_checks_both_chapters(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"profile.json"
            locked = check.experiment()
            path.write_text(json.dumps(locked), encoding="utf8")
            check.verify_profile(path)
            for key in ("selected", "previous", "seeds", "game_starts", "cases_per_regime"):
                path.write_text(json.dumps({**locked, key: None}), encoding="utf8")
                with self.assertRaisesRegex(ValueError, key):
                    check.verify_profile(path)

    def test_1000_windows_group_and_cover(self):
        rng = random.Random(381258)
        self.assertEqual(WINDOW, 10)
        for _ in range(1000):
            history = [(Following(rng.uniform(0, 38), rng.uniform(0, 38), rng.uniform(.1, 120)),
                        rng.uniform(-5, 2)) for _ in range(rng.randint(1, 18))]
            raw = MODEL.estimate(iter(history))
            self.assertEqual(raw, MODEL.estimate(history[-10:]))
            self.assertTrue(all(math.isfinite(p) and p > 0 for p in raw.weights))
            self.assertAlmostEqual(sum(raw.weights), 1.)
            grouped = group_headways(raw)
            self.assertEqual(grouped.headways, Belief().headways)
            self.assertEqual(grouped.weights, tuple(sum(raw.weights[i:i+2]) for i in (0, 2, 4)))
            support = credible_belief(grouped)
            masses = [dict(grouped.items())[h] for h in support.headways]
            self.assertLess(sum(masses[:-1]), .85)
            self.assertGreaterEqual(sum(masses), .85)
            self.assertTrue(all(0 < v <= 40.000001 for v in MODEL.free_speeds(history[-1][0])))
        self.assertEqual(MODEL.free_speeds(Following(0., 0., 1.)), MODEL.speeds)

    def test_reliability_counts_all_classes_including_zero_and_one(self):
        frame = grid.classification([.7, 1.3, 2.], np.array([[1., 0., 0.], [.2, .7, .1],
                                                            [.3, .6, .1]]), Belief())
        bins = check.class_reliability(frame)
        self.assertEqual(bins.groupby("category")["count"].sum().tolist(), [3, 3, 3])
        low = bins[(bins.category == "long") & (bins.bin_index == 0)].iloc[0]
        self.assertAlmostEqual(low.frequency, 1/3)
        self.assertAlmostEqual(low.probability, .2/3)
        retained = check.support_reliability(frame).set_index("size")
        self.assertEqual(retained.loc[2, "count"], 2)
        self.assertAlmostEqual(retained.loc[2, "probability"], .9)
        self.assertAlmostEqual(retained.loc[2, "frequency"], .5)

    def test_linear_following_fewer_confident_mistakes(self):
        truth, histories = grid.sample_data(600, 768234, linear=True)
        old, new = [check.class_metrics(check.score(truth, histories, m)) for m in (SHARED, MODEL)]
        self.assertGreater(new["high_n"], 0)
        self.assertLess(new["high_errors"], old["high_errors"])
        self.assertGreater(new["high_accuracy"], old["high_accuracy"])
        self.assertGreater(new["coverage85"], old["coverage85"])

    def test_game_prefix_reset_and_changed_first_decision(self):
        case = next(cases(40, 210000))
        history = hw.warmup(*case[2:])
        self.assertNotIn(hw.RECALIBRATED, hw.METHODS)
        game = hw.initialize(history[:1], hw.RECALIBRATED, calibration())
        states, observations = [], []
        for t, scene in history:
            rear, front = scene.adjacent, scene.front
            state = Following(rear.v, front.v, front.s-rear.s-hw.LENGTH)
            if states:
                observations.append((states[-1], (state.speed-states[-1].speed)/.5))
                game.model.observe(t, scene)
            states.append(state)
            self.assertEqual(game.model.belief, MODEL.estimate(observations))
            self.assertEqual(game.support, credible_belief(MODEL.classes(observations)))
        game.model.observe(t+1., scene)
        self.assertEqual(game.model.belief, MODEL.prior)
        game.model.observe(t+1.5, scene._replace(front=rear))
        self.assertFalse(game.model.history)
        self.assertEqual(game.model.acceleration, 0.)
        for method, model, keep, first in ((hw.UNIFIED, SHARED, (1.3,.7), "KEEP"),
                                           (hw.RECALIBRATED, MODEL, (1.3,2.), "LEFT")):
            logs = []
            result, rows = hw.run(history, case[-1], method, calibration(), plan_log=logs)
            self.assertEqual(logs[0][1], model.estimate(observations))
            self.assertEqual(logs[0][2].headways, keep)
            self.assertEqual(logs[0][3], first)
            self.assertTrue(measure(rows, subdivisions=20).safe)
            self.assertTrue(result["completed"])
            self.assertEqual(result["status"], "finished")
