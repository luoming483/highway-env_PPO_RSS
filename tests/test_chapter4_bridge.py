from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from core.behavior import Belief, Following, credible_belief, group_headways
from core.fsm import LaneChangeState
from core.headway import RECALIBRATED_MODEL, SHARED, THESIS_MODEL
from ppo.multilane_env import MultiLaneWeightEnv, weights
from simulation.planning import highway, multilane as ml
from simulation.planning.calibrated import calibration
from simulation.planning.model import coast
from tools.chapter4 import bridge
from tools.chapter4.common import DEV, GRID, OURS, SEEDS, STEPS, SUITES, rollout


class Chapter4BridgeTests(unittest.TestCase):
    def test_original_three_nodes_and_six_point_policy_input(self):
        case = ml.make_case("S1", 4100)
        legacy = ml.Corridor(case)
        self.assertTrue(all(m.belief.headways == Belief().headways for m in legacy.game.models.values()))
        for profile in (SHARED, RECALIBRATED_MODEL, THESIS_MODEL):
            env = MultiLaneWeightEnv(estimator=profile)
            observation, _ = env.reset(options={"case": case})
            world = env.world
            self.assertEqual(legacy.history, world.history)
            self.assertEqual(observation.shape, (18,))
            self.assertEqual(env.action_space.shape, (3,))
            front, rear = ml.nearby(world.cars, world.idx+1, world.ego.s)
            states = []
            for _, _, cars in world.history:
                v, leader = cars[rear.vid].car, cars[front.vid].car
                states.append(Following(v.v, leader.v, leader.s-v.s-ml.LENGTH))
            history = [(a, (b.speed-a.speed)/ml.CYCLE) for a,b in zip(states, states[1:])]
            posterior = profile.estimate(history)
            self.assertEqual(world.game.models[rear.vid].belief, posterior)
            self.assertEqual(observation[14], np.float32(posterior.mean/2))
            self.assertEqual(world.game.support(rear.vid), credible_belief(profile.classes(history)))
            self.assertNotEqual(observation[14], np.float32(world.game.support(rear.vid).mean/2))

    def test_changed_leader_resets_only_affected_observations(self):
        world = ml.Corridor(ml.make_case("S1", 4100), estimator=SHARED)
        _, rear = ml.nearby(world.cars, 1, world.ego.s)
        other = ml.nearby(world.cars, 0, world.ego.s)[1]
        model = world.game.models[rear.vid]
        self.assertEqual(len(model.history), 9)
        # Once the ego becomes the leader, the previous pair is no longer valid.
        world.game.observe(.5, world.cars, world.ego, ml.LANES[1]-2.1)
        self.assertEqual(world.game.leaders[rear.vid], "ego")
        self.assertEqual(len(model.history), 1)
        self.assertEqual(model.belief, SHARED.prior)
        self.assertEqual(model.acceleration, 0.)
        self.assertEqual(len(world.game.models[other.vid].history), 10)
        world.game.observe(1., world.cars, world.ego, ml.LANES[1])
        self.assertEqual(len(model.history), 2)
        world.game.observe(1.5, world.cars, world.ego, ml.LANES[0])
        self.assertEqual(len(model.history), 1)
        self.assertEqual(model.belief, SHARED.prior)

    def test_chapter3_responses_on_both_sides(self):
        world = ml.Corridor(ml.make_case("S4", 4100), estimator=SHARED)
        highway_game = highway.HighwayGame(highway.UNIFIED, calibration())
        for lane in (0, 2):
            front, rear = ml.nearby(world.cars, lane, world.ego.s)
            self.assertLess(rear.car.s, world.ego.s)
            self.assertGreater(front.car.s, world.ego.s)
            model = world.game.models[rear.vid]
            highway_game.model.belief = model.belief = Belief(SHARED.prior.headways, (.24,.23,.2,.2,.08,.05))
            highway_game.model.acceleration = model.acceleration
            self.assertEqual(model.fit, highway_game.model.fit)
            self.assertEqual(world.game.support(rear.vid), highway_game.support)
            self.assertEqual(highway_game.support.headways, (.7,1.3))
            p = ml.Lateral(0., ml.LANES[lane], ml.LANES[1])
            ego = coast(world.ego)
            y, dy, _ = p.at(ml.T)
            box = ml.envelope(y, dy, ego.v)
            local = box._replace(y=box.y+ml.TARGET-p.target)
            reference = highway_game.responses(rear.car, ego, local, p.duration/2, .4)
            actual = world.game.responses(rear, ego, box, p, 0.)
            for (q, r), (expected, answer) in zip(actual, reference, strict=True):
                self.assertEqual(q, expected)
                np.testing.assert_array_equal(r.acceleration, answer.acceleration)
                np.testing.assert_array_equal(r.path.x, answer.path.x)
                np.testing.assert_array_equal(r.path.v, answer.path.v)

    def test_action_reaches_qp_and_fsm_still_aborts(self):
        env = MultiLaneWeightEnv(estimator=SHARED)
        log = ml.CorridorLog()
        env.reset(options={"case": ml.make_case("S3", 4100), "log": log})
        w = env.world
        with patch.object(ml, "weighted_qp", wraps=ml.weighted_qp) as qp:
            env.step(GRID[19])
            self.assertTrue(qp.called)
            for call in qp.call_args_list:
                np.testing.assert_array_equal(call.args[3], weights(GRID[19]))
        self.assertEqual(w.fsm.state, LaneChangeState.PREPARATION)
        w.cycle(ml.BASE)
        self.assertEqual(w.fsm.state, LaneChangeState.EXECUTION)
        w.cars = tuple(replace(c, car=w.ego) if c.vid == 3 else c for c in w.cars)
        w.cycle(ml.BASE)
        self.assertEqual(w.aborts, 1)
        self.assertEqual(w.fsm.state, LaneChangeState.COOLDOWN)
        self.assertEqual(log.plans[-1], log.plans[-2])

    def test_replay_checks_and_detects_weight_or_support_changes(self):
        log = ml.CorridorLog()
        policy = lambda obs: np.array([obs[1], -.4, obs[3]])
        result, trace, actions = rollout("nominal", ("S3", 4100), OURS, policy, estimator=SHARED, log=log)
        self.assertEqual(result["completion"], 1)
        audit, plans, queries = bridge.audit_episode(SHARED, trace, actions, log)
        self.assertGreater(audit["weight_changes"], 0)
        self.assertGreater(audit["response_queries"], 0)
        self.assertEqual(queries.shape[1], len(bridge.QUERY_FIELDS))
        np.testing.assert_allclose(queries[:, 2:8].sum(axis=1), 1.)
        np.testing.assert_allclose(queries[:, 8:].sum(axis=1), 1.)
        np.testing.assert_allclose(plans[:, 1:].sum(axis=1), 1.5)
        tampered = replace(log, plans=[(0., *ml.BASE), *log.plans[1:]])
        with self.assertRaises(AssertionError):
            bridge.audit_episode(SHARED, trace, actions, tampered)
        raw = SHARED.prior
        invalid = replace(log, responses={(0., 3): (raw, credible_belief(raw))})
        with self.assertRaises(ValueError):
            bridge.audit_episode(SHARED, trace, actions, invalid)

    def test_randomized_observation_and_grouping_invariants(self):
        rng = np.random.default_rng(485601)
        for profile in (SHARED, RECALIBRATED_MODEL):
            env = MultiLaneWeightEnv(estimator=profile)
            for _ in range(10):
                env.reset(seed=int(rng.integers(1, 10000)))
                for _ in range(8):
                    obs, reward, *_ = env.step(rng.uniform(-1., 1., 3))
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertTrue(np.isfinite(reward))
                    game = env.world.game
                    for vid, model in game.models.items():
                        self.assertEqual(model.belief.headways, SHARED.prior.headways)
                        self.assertAlmostEqual(sum(model.belief.weights), 1.)
                        self.assertEqual(game.support(vid), credible_belief(group_headways(model.belief)))

    def test_locked_profiles_training_archive_and_split(self):
        holdout = bridge.suites("holdout")
        self.assertEqual([len(v) for v in holdout.values()], [120,80,90])
        old = set(DEV).union(*SUITES.values(), *bridge.suites("development").values())
        self.assertFalse(old.intersection(set().union(*holdout.values())))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"profile.json"
            for raw in (asdict(SHARED), {"selected": asdict(SHARED)}):
                path.write_text(json.dumps(raw), encoding="utf8")
                self.assertEqual(bridge.resolve_profile(str(path))[1], SHARED)
            path.write_text(json.dumps({"selected": asdict(THESIS_MODEL)}), encoding="utf8")
            self.assertEqual(bridge.resolve_profile(str(path)), bridge.resolve_profile("thesis"))
            path.write_text(json.dumps(asdict(replace(SHARED, prior=Belief()))), encoding="utf8")
            with self.assertRaises(ValueError):
                bridge.resolve_profile(str(path))
            (root/"models").mkdir()
            (root/"data").mkdir()
            for seed in SEEDS:
                (root/"models"/f"ppo_{seed}.zip").write_bytes(bytes([seed]))
            config = dict(selected=asdict(SHARED), response=calibration()["fit"], seeds=SEEDS,
                          steps=[STEPS]*len(SEEDS), static_index=19, static_action=GRID[19],
                          no_checkpoint_selection=True, no_seed_selection=True,
                          policy_sha256=bridge.model_hashes(root))
            (root/"data"/"training.json").write_text(json.dumps(config), encoding="utf8")
            self.assertEqual(bridge.policy_config(root, SHARED)["static_index"], 19)
            with self.assertRaises(ValueError):
                bridge.policy_config(root, RECALIBRATED_MODEL)
            (root/"models"/"ppo_1.zip").write_bytes(b"different policy")
            with self.assertRaises(ValueError):
                bridge.policy_config(root, SHARED)
