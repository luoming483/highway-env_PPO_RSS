import unittest

import numpy as np

from core import Maneuver
from core.behavior import Belief, Following
from core.cutin import HORIZON, ResponseFit
from simulation.planning.calibrated import Calibrated, response_path
from simulation.planning.model import (DT, GAP, HOME, TARGET, TTC, B, T, Car, Lateral, Motion,
                                 audit, clearance, coast, envelope, motion)
from simulation.planning.planner import TrajectoryGame, evaluate
from simulation.planning.response import follower
from simulation.planning.world import Execution, adjacent_action, initial, measure, run


class GeometryTests(unittest.TestCase):
    def test_dense_audit_catches_ttc_just_before_leaving_lane(self):
        rows = [(t, 20*t, 20, 0, HOME+2.05+2*t, 2, -80+20*t, 20, 0,
                 100+20*t, 20, 14.99+15*t, 15) for t in (0., DT)]
        box = envelope(np.array([r[4] for r in rows]), 2., 20.)
        np.testing.assert_array_equal(box.active(HOME), [True, False])
        np.testing.assert_array_equal(box.bracket(HOME), [True, True])
        self.assertTrue(measure(rows, subdivisions=1).safe)
        self.assertLess(measure(rows).ttc, TTC)

    def test_four_exact_segments(self):
        u = np.array([1., -1., 2., -2.])
        m = motion(Car(0., 20.), u)
        np.testing.assert_allclose(m.v[::round(2/DT)], [20, 22, 20, 24, 20])
        self.assertAlmostEqual(m.x[-1], 172.)
        np.testing.assert_allclose(np.diff(m.v)/DT, B@u, atol=1e-10)

    def test_rotating_overlap_between_old_samples(self):
        # At 1.35 s the projected width already reaches the adjacent lane.
        y, dy, _ = Lateral(0.).at(np.array([1.35]))
        v = np.array([19.])
        box = envelope(y, dy, v)
        self.assertTrue(box.active(TARGET)[0])
        self.assertFalse(envelope(y, 0., v).active(TARGET)[0])
        self.assertFalse(audit(Motion(np.zeros(1), v), box,
                               [(Motion(np.array([9.]), v), TARGET)]).safe)

    def test_order_and_ttc_after_passing(self):
        ego = Motion(np.array([0., 0.]), np.array([20., 20.]))
        other = Motion(np.array([-15., 15.]), np.array([25., 25.]))
        box = envelope(TARGET, 0., ego.v)
        gap, closing = clearance(ego, other, box)
        np.testing.assert_allclose(gap, [10.2, 10.2])
        np.testing.assert_allclose(closing, [5., -5.])
        self.assertAlmostEqual(audit(ego, box, [(other, TARGET)]).ttc, 2.04)
        scene = initial(25., 20., 15.)._replace(adjacent=Car(15., 25.))
        self.assertEqual(adjacent_action(scene, TARGET, 1.3), adjacent_action(scene, HOME, 1.3))
        path = coast(scene.ego)
        answer = follower(scene.adjacent, path, envelope(np.full_like(T, TARGET), 0., path.v))
        np.testing.assert_array_equal(answer.acceleration, 0.)


class PlannerTests(unittest.TestCase):
    def test_completed_path_does_not_retrigger(self):
        executor = Execution(TrajectoryGame("M1"))
        scene = initial(18., 42., 14.)
        executor.step(scene, 0.)
        executor.step(scene, 1.)
        for t in (4., 5., 6., 7., 8.):
            decision, command, plan = executor.step(scene, t)
            self.assertEqual(decision.maneuver, Maneuver.KEEP)
            self.assertIsNone(command.trigger)
            self.assertEqual(plan.path.at(t)[0], TARGET)

    def test_a_pass_before_visible_intent_cannot_induce_braking(self):
        ego = coast(Car(0, 20))
        y, dy, _ = Lateral(2.).at(T)
        result = follower(Car(-12, 32), ego, envelope(y, dy, ego.v))
        np.testing.assert_array_equal(result.acceleration, 0.)

    def test_c1_nominal_infeasibility_is_not_a_veto(self):
        scene = initial(25., 16., 15.)
        trial = evaluate(scene, 0., Lateral(0.), -1, "M1")
        self.assertIsNone(evaluate(scene, 0., Lateral(0.), -1, "M2"))
        self.assertFalse(trial.cv_feasible)
        self.assertTrue(trial.check.safe)
        # Re-evaluate against the final plan, never the trial response.
        ego = motion(scene.ego, trial.u)
        y, dy, _ = trial.path.at(T)
        box = envelope(y, dy, ego.v)
        rear = follower(scene.adjacent, ego, box)
        self.assertEqual(trial.check, audit(ego, box, [(rear.path, TARGET),
                         (coast(scene.front), TARGET), (coast(scene.current), HOME)]))
        np.testing.assert_array_equal(rear.acceleration, follower(scene.adjacent, ego, box).acceleration)

    def test_abort_preserves_lateral_derivatives(self):
        executor = Execution(TrajectoryGame("M1"))
        scene = initial(18., 42., 14.)
        self.assertIsNone(executor.step(scene, 0.)[1].trigger)
        _, cmd, plan = executor.step(scene, 1.)
        self.assertEqual(cmd.trigger, Maneuver.LEFT)
        _, cmd, back = executor.step(initial(34., 4., 14.), 1.5, .5)
        self.assertTrue(cmd.abort)
        self.assertTrue(back.check.safe)
        np.testing.assert_allclose(plan.path.at(1.5), back.path.at(1.5))
        np.testing.assert_allclose(back.path.at(4.5), (HOME, 0., 0.), atol=1e-12)

    def test_close_overtake_replay(self):
        for seed, family, method in [(14, 2, "M1"), (4, 4, "M1_no_brake_cost")]:
            r = np.random.default_rng(seed+100)
            gaps = (35, 45) if family == 2 else (18, 25)
            s = initial(r.uniform(23, 27), r.uniform(*gaps), r.uniform(14, 17))
            result, rows = run(s, method, r.uniform(.7, 2.2))
            self.assertEqual(result["status"], "finished")
            self.assertTrue(result["safe"])
            self.assertAlmostEqual(rows[-1][1], 200.)
            if family == 4:
                self.assertGreater(result["aborts"], 0)

    def test_randomized_accepted_paths(self):
        rng = np.random.default_rng(2026)
        counts = [0, 0]
        for i in range(80):
            scene = initial(rng.uniform(16, 30), rng.uniform(5, 50), rng.uniform(13, 19))
            p = evaluate(scene, 0., Lateral(rng.choice([0., .5, 1., 2.])), -1, ("M1", "M2")[i % 2])
            if p is None:
                continue
            counts[i % 2] += 1
            self.assertGreaterEqual(p.check.gap, GAP)
            self.assertGreaterEqual(p.check.ttc, TTC)
            self.assertFalse(p.check.collision)
            self.assertTrue(np.max(abs(np.diff(np.r_[0., p.u]))) <= .800001)
            self.assertTrue(np.all((-3. <= p.u) & (p.u <= 2.)))
        self.assertGreater(min(counts), 0)


class CutInTests(unittest.TestCase):
    def setUp(self):
        self.fit = ResponseFit(0., .2, .3, .01, .4)

    def test_delayed_bounded_command(self):
        state = Following(18, 16, 15)
        a = self.fit.command(state, 1.3, 0.)
        self.assertLess(a, 0.)
        self.assertLess(a, self.fit.command(state, 1.3, 0., lead_accel=1.))
        car = Car(0., 18.)
        response = response_path(car, 1., self.fit.delay, a)
        np.testing.assert_allclose(response.path.v[T <= 1.4], 18.)
        expected = self.fit.speed(state, Belief((1.3,), (1.,)), 0.)
        self.assertAlmostEqual(response.path.v[-1], expected)
        self.assertNotEqual(expected, self.fit.speed(state, Belief((.7,), (1.,)), 0.))
        with self.assertRaises(ValueError):
            ResponseFit(0., 0., 0., 0., HORIZON)

    def test_randomized_response_is_a_bounded_minimum(self):
        rng = np.random.default_rng(55)
        for _ in range(100):
            state = Following(rng.uniform(0, 30), rng.uniform(0, 30), rng.uniform(.1, 60))
            h = rng.uniform(.7, 2.)
            a = self.fit.command(state, h, 0.)
            d = HORIZON-self.fit.delay
            def loss(z):
                final = state.speed+z*d
                gap = state.gap+(state.lead_speed-state.speed)*HORIZON-.5*z*d*d
                return z*z+.3*(state.lead_speed-final)**2+.01*(gap-2.-h*final)**2
            feasible = np.linspace(max(-4., -state.speed/d), 2., 51)
            self.assertLessEqual(loss(a), np.min(loss(feasible))+1e-9)
            self.assertGreaterEqual(a, feasible[0])
            self.assertLessEqual(a, 2.)

    def test_prior_and_posterior_have_shared_support(self):
        from dataclasses import asdict
        config = dict(prior=asdict(Belief()), fit=asdict(self.fit), sigma=.75, ridge=[0.]*6)
        prior, posterior = [Calibrated(mode, config) for mode in ("prior", "continuous")]
        s = initial(20., 20., 14.)._replace(front=Car(6., 20.))
        for model in (prior, posterior):
            for t in (0., .5, 1.):
                model.observe(t, s)
        self.assertGreater(posterior.max_shift, 0.)
        self.assertEqual(prior.max_shift, 0.)
        a, b = [m.responses(s.adjacent, coast(s.ego), 1.5) for m in (prior, posterior)]
        self.assertEqual(len(a), len(b))
        for (_, x), (_, y) in zip(a, b):
            np.testing.assert_allclose(x.path.v, y.path.v)
        posterior.observe(4., s)
        self.assertAlmostEqual(posterior.belief.mean, prior.belief.mean)
