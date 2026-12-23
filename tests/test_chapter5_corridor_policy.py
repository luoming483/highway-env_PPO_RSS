import json
import unittest
from unittest.mock import patch

import numpy as np

from core.behavior import Belief
from core.fsm import LaneChangeState
from core.headway import RECALIBRATED_MODEL, SHARED
from ppo.multilane_env import weights
from simulation.planning import highway as hw, multilane as ml
from simulation.planning.calibrated import calibration
from simulation.planning.model import Car, LENGTH, Scene
from simulation.planning.world import measure
from tools.chapter3.run_experiment import cases
from tools.chapter3.unified_study import ARCHIVE, verify_frozen
from tools.chapter4.common import OUT, SEEDS
from tools.chapter5.corridor_policy import CorridorPolicy, observation


POSTERIOR = Belief(SHARED.prior.headways, (1., 0., 0., 0., 0., 0.))
SCENE = Scene(Car(96., 22., .6), Car(96.-LENGTH-18., 25.), Car(96.+LENGTH+60., 27.),
              Car(96.+LENGTH+32., 20., -.4))
KEEP = LaneChangeState.LANE_KEEPING
HAS_MODELS = all((OUT/"models"/f"ppo_{i}.zip").is_file() for i in SEEDS)


class CorridorInputTests(unittest.TestCase):
    def test_manual_features_and_passing_vehicle(self):
        obs, rear = observation(SCENE, POSTERIOR, 0, LaneChangeState.PREPARATION, 2.)
        self.assertEqual(rear, "adjacent")
        expected = [-.5, 1., .2, .5, -1., 1./3, .1, 32./60, .25, -.2,
                    1., 1., -.625, .3, .35, 0., 2., 2.]
        np.testing.assert_array_equal(obs, np.array(expected, dtype=np.float32))
        passed = SCENE._replace(adjacent=Car(96.+LENGTH+12., 24.))
        new, rear = observation(passed, POSTERIOR, 0, KEEP, 0.)
        self.assertIsNone(rear)
        np.testing.assert_allclose(new[10:15], [1., .2, -.25, 2., 0.])
        # Crossing paths can put the other vehicle in the rear slot.
        swapped = passed._replace(front=SCENE.adjacent)
        v, rear = observation(swapped, POSTERIOR, 0, KEEP, 0., prior=RECALIBRATED_MODEL.prior)
        self.assertEqual(rear, "front")
        self.assertAlmostEqual(v[14], RECALIBRATED_MODEL.prior.mean/2)
        self.assertNotAlmostEqual(v[14], POSTERIOR.mean/2)
        # The original lane is now to the right. There is no third lane.
        v, rear = observation(swapped, POSTERIOR, 1, KEEP, 0.)
        self.assertIsNone(rear)
        np.testing.assert_allclose(v[7:], [.2, -.25, 0., 0., 2., 0., 2., 0., 1., 32./60, 2.])

    def test_random_vehicle_order_and_lane_masks(self):
        rng = np.random.default_rng(412851)
        for _ in range(1000):
            cars = [Car(*rng.uniform([-200, 0, -5], [600, 35, 3])) for _ in range(4)]
            scene = Scene(*cars)
            idx = int(rng.integers(2))
            obs, rear = observation(scene, POSTERIOR, idx, KEEP, rng.uniform(-20, 20))
            self.assertEqual(obs.shape, (18,))
            self.assertTrue(np.isfinite(obs).all() and (abs(obs) <= 2.).all())
            self.assertEqual((obs[10], obs[15]), (1-idx, idx))
            behind = [(c.s, k) for c, k in ((scene.adjacent, "adjacent"), (scene.front, "front"))
                      if not idx and c.s < scene.ego.s]
            self.assertEqual(rear, max(behind)[1] if behind else None)
            mean = {"adjacent": POSTERIOR.mean, "front": SHARED.prior.mean, None: 0.}[rear]
            self.assertAlmostEqual(obs[14], mean/2)

    def test_base_and_invalid_inputs(self):
        policy = CorridorPolicy("base")
        self.assertEqual(policy(SCENE, POSTERIOR, 0, KEEP, 0., 0.), ml.BASE)
        with self.assertRaises(ValueError):
            policy(SCENE, POSTERIOR, 0, KEEP, 0., .5)
        for lane, jerk, belief in ((2, 0., POSTERIOR), (0, np.nan, POSTERIOR), (0, 0., Belief())):
            with self.assertRaises(ValueError):
                observation(SCENE, belief, lane, KEEP, jerk)
        with self.assertRaises(ValueError):
            CorridorPolicy("online", estimator=SHARED, prior=RECALIBRATED_MODEL.prior)

    def test_weighted_qp_matches_unconstrained_four_segment_minimum(self):
        car = Car(0., 27.5)
        solutions = []
        for action in ((1., -1., 0.), (-1., 1., 1.)):
            cost = weights(action)
            h, q = ml.quadratic(car, cost)
            optimum = np.linalg.solve(2*h, -q)
            self.assertLess(max(abs(optimum)), .8)
            u = hw.qp(car, None, [], desired=hw.DES, cost_terms=(h, q))
            self.assertLess(ml.objective(car, u, cost)-ml.objective(car, optimum, cost), 1.e-7)
            solutions.append(u)
        self.assertGreater(np.linalg.norm(solutions[0]-solutions[1]), .05)


@unittest.skipUnless(HAS_MODELS, "Requires the archived Chapter 4 policies")
class PolicyTransferTests(unittest.TestCase):
    def test_three_final_networks_match_direct_torch_and_freeze(self):
        import torch
        from stable_baselines3 import PPO
        fixed = CorridorPolicy("fixed")
        np.testing.assert_array_equal(fixed(SCENE, POSTERIOR, 0, KEEP, 0., 0.), weights((1., -1., 0.)))
        for learner in SEEDS:
            online = CorridorPolicy("online", learner)
            frozen = CorridorPolicy("frozen", learner)
            self.assertIs(online._policy, frozen._policy)
            net = PPO.load(OUT/"models"/f"ppo_{learner}.zip", device="cpu").policy
            for t in (0, 1):
                args = (SCENE, POSTERIOR, t, KEEP, 0., t)
                applied = online(*args)
                held = frozen(*args)
                obs = torch.tensor([online.records[-1]["obs"]], dtype=torch.float32)
                with torch.no_grad():
                    latent = net.mlp_extractor.forward_actor(obs)
                    action = torch.tanh(net.action_net(latent))[0].numpy()
                np.testing.assert_array_equal(online.records[-1]["action"], action)
                np.testing.assert_array_equal(applied, weights(action))
                np.testing.assert_array_equal(held, online.records[0]["weights"])
            self.assertEqual([r["inferred"] for r in frozen.records], [True, False])
            self.assertNotEqual(online.records[0]["weights"], online.records[1]["weights"])
            json.dumps(online.records, allow_nan=False)

    def test_cost_reaches_every_qp_and_ranking_on_both_half_seconds(self):
        case = next(cases(1, 50000))
        history = hw.warmup(*case[2:])
        policy = CorridorPolicy("online", 0)
        base_plan, base_qp, objective = hw.HighwayGame.plan, hw.qp, ml.objective
        plans, qp_calls, rankings, events = [], [], [], []

        def plan(game, scene, now, *args, **kwargs):
            plans.append((now, game.weights))
            current = policy.records[int(now)]["weights"]
            np.testing.assert_array_equal(game.weights, current)
            decision, choices = base_plan(game, scene, now, *args, **kwargs)
            for selected in choices.values():
                path = selected.path
                changing = path.target == hw.TARGET and now < path.start+path.duration
                penalty = .012+.005*max(0., path.start-now) if changing else 0.
                self.assertAlmostEqual(selected.cost, objective(scene.ego, selected.u, current)+penalty)
            return decision, choices

        def qp(car, *args, **kwargs):
            now, cost = plans[-1]
            qp_calls.append(now)
            h, q = ml.quadratic(car, cost)
            actual_h, actual_q = kwargs["cost_terms"]
            np.testing.assert_array_equal(actual_h, h)
            np.testing.assert_array_equal(actual_q, q)
            return base_qp(car, *args, **kwargs)

        def score(car, u, cost):
            rankings.append(plans[-1][0])
            np.testing.assert_array_equal(cost, plans[-1][1])
            return objective(car, u, cost)

        with (patch.object(hw.HighwayGame, "plan", new=plan), patch.object(hw, "qp", new=qp),
              patch.object(ml, "objective", new=score)):
            result, trace = hw.run(history, case[-1], hw.UNIFIED, calibration(),
                                   cost_policy=policy, events=events)
        self.assertTrue(result["completed"] and measure(trace, subdivisions=20).safe)
        self.assertEqual({t for t, _ in plans}, set(qp_calls))
        self.assertEqual({t for t, _ in plans}, set(rankings))
        self.assertEqual(plans[0][1], plans[1][1])
        self.assertNotEqual(plans[1][1], plans[2][1])
        self.assertEqual([r["state"] for r in policy.records[:3]], ["lane_keeping", "preparation", "execution"])
        self.assertEqual(events[2]["reason"], "lane_change_triggered")
        # Read the input before this planning cycle confirms the new lane.
        self.assertEqual(events[8]["reason"], "lane_change_complete")
        self.assertEqual((policy.records[4]["state"], policy.records[4]["lane"]), ("execution", 0))
        self.assertEqual((policy.records[5]["state"], policy.records[5]["lane"]), ("cooldown", 1))
        self.assertFalse(policy.records[5]["posterior_used"])

    def test_archive_unchanged_after_cost_policy_episode(self):
        case = next(cases(1, 50000))
        history = hw.warmup(*case[2:])
        before, original = hw.run(history, case[-1], hw.UNIFIED, calibration())
        hw.run(history, case[-1], hw.UNIFIED, calibration(), cost_policy=CorridorPolicy("online", 1))
        after, rerun = hw.run(history, case[-1], hw.UNIFIED, calibration())
        self.assertEqual(before, after)
        np.testing.assert_array_equal(original, rerun)
        if (ARCHIVE/"original"/"traces"/"50000_c85.npz").is_file():
            logs = []
            _, frozen = hw.run(history, case[-1], hw.OURS, calibration(), plan_log=logs)
            verify_frozen(50000, 50000, frozen, logs)
