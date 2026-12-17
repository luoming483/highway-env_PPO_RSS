"""Deterministic Chapter 3 scenarios. No raw archives or run directories required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from core import Maneuver
from core.behavior import Belief, credible_belief
from simulation.planning import calibrated
from simulation.planning.highway import (FIXED, HISTORY, MOBIL, OURS, PRIOR, RIDGE, ROAD,
                                   attention, driver, initialize, run, warmup)
from simulation.planning.model import HOME, LENGTH, T, TARGET, Lateral, audit, coast, envelope
from simulation.planning.response import Response, follower
from simulation.planning.world import measure
from tools.chapter3.run_experiment import REGIMES, cases, controlled
from tools.journal import holm, paired

# Rounded training parameters. Keep tests independent of the local results cache.
CAL = dict(prior=dict(headways=[.7,1.3,2.], weights=[.442737,.332559,.224704]),
           fit=dict(delay=.4, bias=-.01458, persistence=.1288, speed_weight=.20155, gap_weight=.004217),
           ridge=[-.90017,-.1385,1.0663,.3586,.3655,.0933], sigma=.75)


class CalibrationTests(unittest.TestCase):
    def test_frozen_fit_and_local_precedence(self):
        from tools.chapter2.fetch_us101 import REVISION

        frozen = json.loads(calibrated.FROZEN_CALIBRATION.read_text(encoding="utf8"))
        self.assertEqual(frozen["revision"], REVISION)
        self.assertEqual(frozen["horizon"], calibrated.HORIZON)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cutin.json"
            with patch.object(calibrated, "LOCAL_CALIBRATION", path):
                load = calibrated.calibration.__wrapped__  # bypass the process-wide cache
                model = calibrated.Calibrated("continuous", load())
                self.assertEqual(model.prior.headways, (.7, 1.3, 2.))
                self.assertAlmostEqual(model.fit.delay, .4)
                path.write_text(json.dumps(dict(frozen, sigma=.5)), encoding="utf8")
                self.assertEqual(load()["sigma"], .5)
                path.write_text("{", encoding="utf8")
                with self.assertRaises(json.JSONDecodeError):
                    load()


class SupportTests(unittest.TestCase):
    def test_prior_and_concentrated_posteriors(self):
        prior = Belief(weights=tuple(p/1001 for p in (443,333,225)))
        self.assertEqual(credible_belief(prior).headways, prior.headways)
        polite = credible_belief(Belief(weights=(.06,.34,.6)))
        self.assertEqual(polite.headways, (2.,1.3))
        self.assertAlmostEqual(polite.weights[0], .6/.94)
        self.assertEqual(credible_belief(Belief(weights=(.88,.09,.03))), Belief((.7,), (1.,)))

    def test_boundary_ties_and_invalid_coverage(self):
        b = Belief(weights=(.5,.5,0.))
        self.assertEqual(credible_belief(b,.5).headways, (.7,))
        self.assertEqual(credible_belief(b,1.).headways, (.7,1.3))
        self.assertEqual(len(credible_belief(Belief(weights=(1.,1e-300,0.)),1.).weights),2)
        for x in (0.,-1.,1.1,float("nan")):
            with self.assertRaises(ValueError):
                credible_belief(b,x)

    def test_random_minimality(self):
        rng = np.random.default_rng(23)
        for _ in range(200):
            p = rng.dirichlet(np.ones(3))
            coverage = rng.uniform(.01, 1.)
            subset = credible_belief(Belief(weights=tuple(p)), coverage)
            k = len(subset.weights)
            self.assertLess(sum(sorted(p, reverse=True)[:k-1]), coverage)
            self.assertGreaterEqual(sum(sorted(p, reverse=True)[:k]), coverage)
            self.assertAlmostEqual(sum(subset.weights),1.)


class HighwayTests(unittest.TestCase):
    def test_window_and_prior_ablation(self):
        hist = warmup(29., 16., 18., 31.5, 58., .7)
        self.assertEqual([t for t,_ in hist], list(np.arange(-4., .5, .5)))
        s = hist[-1][1]
        self.assertAlmostEqual(s.ego.s-s.adjacent.s-LENGTH, 16.)
        self.assertEqual((s.ego.v,s.current.s), (23.5,48.))
        game = initialize(hist, OURS, CAL)
        self.assertLess(game.model.belief.mean,.8)
        self.assertEqual(len(game.model.belief.weights),3)
        self.assertEqual(game.support.headways,(.7,))
        self.assertEqual(initialize(hist, PRIOR, CAL).model.max_shift,0.)
        self.assertEqual(initialize(hist, FIXED, CAL).support.headways,(1.3,))

    def test_excitation_and_terminal_cruise(self):
        for case in cases(5, 9000):
            family, seed, rv, gap, slow, fast, spacing, h = case
            with self.subTest(seed=seed):
                for value, (low, high) in zip((gap,rv,h), REGIMES[family-1]):
                    self.assertTrue(low <= value <= high)
                hist = warmup(*case[2:])
                scene = hist[-1][1]
                rear, front = scene.adjacent, scene.front
                self.assertTrue(25.5 <= rear.v <= 29.5 and abs(rear.a) < .25)
                self.assertTrue(58 <= front.s-rear.s-LENGTH <= 75)
                self.assertTrue(42 <= scene.current.s-LENGTH <= 48)
                self.assertTrue(16.5 <= slow <= 19.5)
                np.testing.assert_allclose([rear.v,-rear.s-LENGTH,front.s-rear.s-LENGTH,front.v],
                                           [rv,gap,spacing,fast],atol=1e-7)
                lead = np.array([s.front.v for t,s in hist])
                self.assertTrue((np.diff(lead[:6]) < 0).all() and (np.diff(lead[5:]) > 0).all())
                self.assertGreater(np.ptp([s.adjacent.v for t,s in hist]), .01)
                self.assertLess(hist[0][1].front.s-hist[0][1].adjacent.s-LENGTH, spacing)
        for h in (.7,1.3,2.):
            game = initialize(controlled(13.,3.1,h), OURS, CAL)
            self.assertEqual(game.support.headways[0], h)

    def test_common_cost_and_one_cycle_guard(self):
        hist = controlled(25.,2.8,1.6)
        scene = hist[-1][1]
        plans = []
        for m in (HISTORY, RIDGE, FIXED, PRIOR, OURS):
            game = initialize(hist,m,CAL)
            with patch("simulation.planning.highway.audit", wraps=audit) as checked:
                plan = game.evaluate(scene,0.,Lateral(0.),-1,coast(scene.adjacent),.4)
            self.assertIsNotNone(plan)
            self.assertEqual(len(checked.call_args.args[0].x), np.count_nonzero(T<=.55))
            plans.append(plan)
        self.assertGreater(plans[-1].rear_braking, plans[0].rear_braking)
        # Different constraints can slightly perturb the numerical QP solution.
        np.testing.assert_allclose([p.cost for p in plans], plans[0].cost, atol=1e-6)

    def test_signal_style_and_physical_intrusion(self):
        s = warmup(28., 15., 19., 30., 60., 1.3)[-1][1]
        self.assertEqual(driver(s,HOME,0.,1.3),driver(s,HOME,.4,1.3))
        self.assertLess(driver(s,HOME,.7,1.3),driver(s,HOME,.4,1.3))
        self.assertEqual(driver(s,HOME,2.,.9),driver(s,HOME,0.,.9))
        self.assertLess(driver(s,TARGET,2.,.9),driver(s,HOME,0.,.9))
        self.assertLess(attention(1.,1.,HOME),attention(1.15,1.,HOME))

    def test_matched_phase_and_credible_unlock(self):
        short, long = [controlled(10.,3.1,h) for h in (.75,1.6)]
        np.testing.assert_allclose(np.asarray(short[-1][1])[:,:2], np.asarray(long[-1][1])[:,:2], atol=1e-7)
        for hist, method, expected in [(short,OURS,Maneuver.KEEP),(long,OURS,Maneuver.LEFT),
                                       (long,PRIOR,Maneuver.KEEP),(long,HISTORY,Maneuver.KEEP),
                                       (short,FIXED,Maneuver.LEFT)]:
            game = initialize(hist,method,CAL)
            self.assertEqual(game.plan(hist[-1][1],0.)[0].maneuver,expected)

    def test_shared_history_and_conditional_responses(self):
        hist = controlled(16.,3.,1.6)
        s = hist[-1][1]
        y, dy, _ = Lateral(0.).at(T)
        box = envelope(y,dy,s.ego.v)
        for method in (RIDGE, OURS):
            game = initialize(hist,method,CAL)
            a = game.responses(s.adjacent,coast(s.ego),box,1.5,.4)[0][1]
            b = game.responses(s.adjacent,coast(s.ego._replace(v=27.)),box,1.5,.4)[0][1]
            self.assertFalse(np.allclose(a.path.v,b.path.v))
            np.testing.assert_allclose(a.path.v[T<=.4],s.adjacent.v)

    def test_braking_veto(self):
        hist = controlled(20.,3.,1.6)
        scene = hist[-1][1]
        game = initialize(hist, FIXED, CAL)
        self.assertIn(Maneuver.LEFT,game.plan(scene,0.)[1])
        rude = Response(coast(scene.adjacent),np.full(len(T)-1,-2.81),0.)
        with patch.object(game,"responses",return_value=[(1.,rude)]):
            self.assertNotIn(Maneuver.LEFT,game.plan(scene,0.)[1])

    def test_locked_abort_and_style_dependent_merge_order(self):
        for h, m, order, aborts in [(.75, FIXED, "after", 1), (.75, OURS, "after", 0),
                                     (1.6, OURS, "before", 0)]:
            result, rows = run(controlled(13.,3.1,h), h, m, CAL)
            self.assertEqual((result["order"],result["aborts"]),(order,aborts))
            self.assertTrue(result["completed"] and result["safe"])
            self.assertTrue(measure(rows, 20).safe)
            self.assertAlmostEqual(rows[-1][1],ROAD)

    def test_random_regimes_and_follower_bounds(self):
        for case in cases(2,7000):
            hist = warmup(*case[2:])
            s = hist[-1][1]
            y, dy, _ = Lateral(0.).at(T)
            answer = follower(s.adjacent, coast(s.ego), envelope(y,dy,s.ego.v), onset_s=.4, command=-.3)
            self.assertTrue(np.isfinite(answer.cost))
            self.assertTrue(np.all((-4.<=answer.acceleration)&(answer.acceleration<=2.)))
            for method in (HISTORY, RIDGE, OURS, MOBIL):
                game = initialize(hist, method, CAL)
                decision, plans = game.plan(s,0.)
                self.assertTrue(plans[decision.maneuver].check.safe)


class StatisticsTests(unittest.TestCase):
    def test_signed_rank_uses_magnitudes_and_handles_ties(self):
        self.assertEqual(paired([0,0],signed_rank=True)["p"],1.)
        delta = [-1,2,3,4,5,6,7,8]
        result = paired(delta,signed_rank=True)
        self.assertAlmostEqual(result["p"],4/256)
        self.assertNotEqual(result["p"],paired(delta)["p"])
        self.assertEqual(result,paired(delta,signed_rank=True))

    def test_ties_sign_test_and_holm_order(self):
        self.assertEqual(paired([0,0])["p"],1.)
        self.assertEqual(paired([0,1,1,1])["p"],.25)
        np.testing.assert_allclose(holm([dict(p=x) for x in (.03,.01,.02)]).holm,[.04,.03,.04])
        with self.assertRaises(ValueError):
            paired([1,np.nan])
