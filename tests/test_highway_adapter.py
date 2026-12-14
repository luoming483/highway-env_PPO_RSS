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
                action = policy.act(env, dt=0.5)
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
        from ppo.config import RESIDUAL_REWARD_CONFIG
        from ppo.residual_env import wrap_game_residual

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

        residual_env = gym.make(
            "highway-v0",
            config={
                "duration": 2,
                "policy_frequency": 2,
                "action": {"type": "DiscreteMetaAction", "longitudinal": True, "lateral": True},
            },
        )
        residual_env = wrap_game_residual(
            residual_env,
            reward_config=RESIDUAL_REWARD_CONFIG,
        )
        try:
            observation, _ = residual_env.reset(seed=42)
            self.assertEqual(residual_env.action_space.n, 3)
            self.assertEqual(observation.shape, residual_env.observation_space.shape)
            self.assertGreater(observation.shape[-1], 8)
            _, neutral_reward, _, _, info = residual_env.step(1)
            self.assertIn("fused_target_accel", info)
            self.assertIn("longitudinal_speed_reference", info)
            self.assertIn("safe_accelerations", info)
            self.assertIn("rl_effective_residual_action", info)
            self.assertIn("residual_gate_intervened", info)
            self.assertIn("reward_jerk_penalty", info)
            self.assertIn("reward_yaw_rate_penalty", info)
            self.assertIn("yaw_rate", info)
            self.assertIn("reward_shaped", info)
            self.assertIn("reward_total", info)
            self.assertAlmostEqual(neutral_reward, info["reward_total"])
            self.assertAlmostEqual(neutral_reward, info["reward_shaped"])
        finally:
            residual_env.close()


if __name__ == "__main__":
    unittest.main()
