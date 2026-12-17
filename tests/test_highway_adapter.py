import unittest
from types import SimpleNamespace
from unittest.mock import patch

from adapters.highway_env import HighwayGamePolicy
from core import FsmConfig, LaneChangeFsm, LaneSnapshot, Maneuver, SceneSnapshot, VehicleState


class HighwayExecutionTests(unittest.TestCase):
    def test_preparation_trigger_execution_abort_and_cooldown(self):
        policy = HighwayGamePolicy(fsm=LaneChangeFsm(FsmConfig(
            minimum_confidence=0, minimum_improvement=0, execution_timeout=1,
        )))
        lane = ("a", "b", 1)
        vehicle = SimpleNamespace(lane_index=lane, target_lane_index=lane)
        base = SimpleNamespace(vehicle=vehicle, action_type=SimpleNamespace(
            actions_indexes={"IDLE": 1, "LANE_LEFT": 0}
        ))
        env = SimpleNamespace(unwrapped=base)
        scene = SceneSnapshot(
            VehicleState(100, 25), LaneSnapshot(True),
            LaneSnapshot(True, front=VehicleState(204, 4)), LaneSnapshot.unavailable(),
        )
        decision = policy.solver.solve(scene)
        keep = decision.safe_accelerations(Maneuver.KEEP)
        self.assertTrue(keep)
        self.assertNotIn(decision.target_accel, keep)
        with patch("adapters.highway_env.build_scene", return_value=scene):
            for state, active in [
                ("preparation", "KEEP"), ("execution", "LEFT"), ("execution", "LEFT"),
                ("cooldown", "KEEP"), ("cooldown", "KEEP"),
            ]:
                preview, maneuver, _ = policy.execution_plan(decision, 1, 0.5, preview=True)
                self.assertEqual(maneuver.name, active)
                action = policy.act(env, dt=0.5, residual_action=1)
                info = policy.last_info
                self.assertEqual(info["game_maneuver"], "LEFT")
                self.assertEqual(info["fsm_state"], state)
                self.assertEqual(info["fsm_reason"], preview.reason)
                self.assertEqual(info["executed_maneuver"], active)
                self.assertEqual(info["executed_min_predicted_ttc"], decision.scores[maneuver].min_ttc)
                self.assertIn(info["fused_target_accel"], keep)
                if action == 0:
                    vehicle.target_lane_index = ("a", "b", 0)
                self.assertEqual(vehicle.target_lane_index[2], 0 if active == "LEFT" else 1)



class HighwayAdapterSmokeTests(unittest.TestCase):
    def test_scene_and_policy_smoke(self):
        try:
            import gymnasium as gym
            import highway_env  # noqa: F401
        except ImportError:
            self.skipTest("optional highway-env dependencies are not installed")

        from adapters.highway_env import HighwayGamePolicy, build_scene

        env = gym.make("highway-v0", config={"duration": 2, "policy_frequency": 2})
        try:
            env.reset(seed=42)
            scene = build_scene(env)
            repeated = build_scene(env)
            self.assertTrue(scene.current.available)
            self.assertEqual(scene.ego.vehicle_id, repeated.ego.vehicle_id)
            policy = HighwayGamePolicy()
            action = policy.act(env)
            self.assertIn(action, env.unwrapped.action_type.actions_indexes.values())
            self.assertAlmostEqual(
                env.unwrapped.vehicle.target_speed,
                policy.last_info["longitudinal_speed_reference"],
            )
            env.step(action)
        finally:
            env.close()

    def test_ppo_passes_only_longitudinal_weights_to_game(self):
        import numpy as np
        from ppo.multilane_env import MultiLaneWeightEnv, weights

        env = MultiLaneWeightEnv()
        self.addCleanup(env.close)
        self.assertEqual(env.action_space.shape, (3,))
        for action in ([1., -1., 0.], [-1., 1., 1.]):
            obs, _ = env.reset(seed=42)
            self.assertTrue(env.observation_space.contains(obs))
            world = env.world
            with patch.object(world.game, "plan", wraps=world.game.plan) as plan, \
                    patch.object(world.fsm, "update", wraps=world.fsm.update) as update:
                env.step(action)
            self.assertEqual(update.call_count, 2)
            self.assertEqual(plan.call_count, 2)
            for call in plan.call_args_list:
                np.testing.assert_array_equal(call.args[4], weights(action))
                self.assertTrue((call.args[4] > 0).all())
                self.assertAlmostEqual(sum(call.args[4]), 1.5)
            self.assertIsNone(world.locked)
        for invalid in ([1., 0., 0., 1.], [0., float("nan"), 1.]):
            with self.assertRaises(ValueError):
                env.step(invalid)


if __name__ == "__main__":
    unittest.main()
