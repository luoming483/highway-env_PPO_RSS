"""Gym wrapper exposing only longitudinal residual actions to PPO."""

from __future__ import annotations

from math import atan2, cos, inf, isfinite, sin
from typing import Any, Mapping

from adapters.highway_env import HighwayGamePolicy, build_scene
from core import ResidualAction
from core.dynamics import ttc


RESIDUAL_ACTION_NAMES = {
    0: "SLOWER_RESIDUAL",
    1: "NEUTRAL_RESIDUAL",
    2: "FASTER_RESIDUAL",
}


def scene_front_ttc(scene: Any) -> float:
    """Compute the observed current-lane front TTC from a scene snapshot."""

    front = scene.current.front
    if front is None:
        return inf
    gap = front.s - scene.ego.s - 0.5 * (front.length + scene.ego.length)
    closing_speed = scene.ego.speed - front.speed
    return ttc(gap, closing_speed)


def angular_rate(previous_heading: float, current_heading: float, dt: float) -> float:
    """Return wrap-safe yaw rate in rad/s."""

    delta = atan2(sin(current_heading - previous_heading), cos(current_heading - previous_heading))
    return delta / max(dt, 1.0e-9)


def shape_residual_reward(
    *,
    speed_after: float,
    actual_accel: float,
    previous_actual_accel: float,
    yaw_rate: float,
    safety_intervened: bool,
    crashed: bool,
    dt: float,
    weights: Mapping[str, float],
) -> tuple[float, dict[str, float]]:
    """Return speed, longitudinal-jerk, yaw-rate and safety terms."""

    def weight(name: str, default: float) -> float:
        return float(weights.get(name, default))

    desired_speed = weight("desired_speed", 28.0)
    actual_jerk = abs(actual_accel - previous_actual_accel) / max(dt, 1.0e-9)
    components = {
        "speed_tracking": -weight("speed_tracking_weight", 2.0)
        * abs(desired_speed - speed_after)
        / max(desired_speed, 1.0),
        "jerk_penalty": -weight("jerk_weight", 0.10)
        * actual_jerk
        / max(weight("jerk_scale", 1.5), 1.0e-9),
        "yaw_rate_penalty": -weight("yaw_rate_weight", 0.10)
        * abs(yaw_rate)
        / max(weight("yaw_rate_scale", 0.15), 1.0e-9),
        "safety_penalty": -weight("safety_intervention_weight", 0.20)
        * float(safety_intervened)
        - weight("collision_weight", 5.0) * float(crashed),
    }
    return sum(components.values()), components


def wrap_game_residual(
    env: Any,
    *,
    safety_projection: bool = True,
    policy: HighwayGamePolicy | None = None,
    reward_config: Mapping[str, float] | None = None,
) -> Any:
    """Make PPO choose only {-1, 0, +1} around the game nominal.

    The wrapped highway-env instance may expose lateral meta-actions internally,
    but the public action space seen by PPO is always Discrete(3). Lateral
    actions are generated exclusively by HighwayGamePolicy's game/FSM path.
    """
    import gymnasium as gym
    import numpy as np
    from gymnasium import spaces

    reward_weights = dict(reward_config or {})

    class GameResidualEnv(gym.Wrapper):
        def __init__(self, wrapped_env: Any) -> None:
            super().__init__(wrapped_env)
            self.action_space = spaces.Discrete(3)
            self.game_policy = policy or HighwayGamePolicy()
            self._candidate_grid = tuple(
                sorted(set(self.game_policy.solver.config.ego_accelerations))
            )
            self._previous_fused_accel = 0.0
            self._previous_actual_accel = 0.0
            self._previous_yaw_rate = 0.0
            self._previous_residual_action = ResidualAction.NEUTRAL
            self._previous_intervened = False
            if not isinstance(self.env.observation_space, spaces.Box):
                raise TypeError("GameResidualEnv requires a Box observation space")
            base_low = np.asarray(self.env.observation_space.low, dtype=np.float32).reshape(-1)
            base_high = np.asarray(self.env.observation_space.high, dtype=np.float32).reshape(-1)
            game_feature_count = 15 + len(self._candidate_grid)
            self.observation_space = spaces.Box(
                low=np.concatenate(
                    (base_low, np.full(game_feature_count, -1.0, dtype=np.float32))
                ),
                high=np.concatenate(
                    (base_high, np.full(game_feature_count, 1.0, dtype=np.float32))
                ),
                dtype=np.float32,
            )

        def _augment_observation(self, observation):
            scene = build_scene(self.env)
            decision = self.game_policy.solver.solve(scene)
            base = self.env.unwrapped
            dt = 1.0 / float(base.config.get("policy_frequency", 1.0))
            command, active_maneuver, decision = self.game_policy.execution_plan(
                decision, int(base.vehicle.lane_index[2]), dt, preview=True
            )
            score = decision.scores.get(active_maneuver) or decision.scores.get(decision.maneuver)
            safe = decision.safe_accelerations(active_maneuver)
            nominal = decision.nominal_acceleration(active_maneuver)
            safe_min = min(safe) if safe else nominal
            safe_max = max(safe) if safe else nominal
            allow_slower, allow_faster, _ = self.game_policy.residual_eligibility(
                scene,
                decision,
                active_maneuver,
                dt,
            )
            minimum_ttc = score.min_ttc if score is not None else float("inf")
            state_index = {
                "lane_keeping": 0.0,
                "preparation": 1.0 / 3.0,
                "execution": 2.0 / 3.0,
                "cooldown": 1.0,
            }[command.state.value]
            game_features = np.asarray(
                [
                    np.clip(nominal / 4.0, -1.0, 1.0),
                    np.clip(safe_min / 4.0, -1.0, 1.0),
                    np.clip(safe_max / 4.0, -1.0, 1.0),
                    np.clip(decision.confidence, 0.0, 1.0),
                    float(active_maneuver),
                    state_index,
                    1.0 if not isfinite(minimum_ttc) else np.clip(minimum_ttc / 10.0, 0.0, 1.0),
                    np.clip(decision.improvement / 5.0, 0.0, 1.0),
                    np.clip(self._previous_fused_accel / 4.0, -1.0, 1.0),
                    np.clip(self._previous_actual_accel / 8.0, -1.0, 1.0),
                    np.clip(self._previous_yaw_rate / 0.3, -1.0, 1.0),
                    float(self._previous_residual_action),
                    float(self._previous_intervened),
                    float(allow_slower),
                    float(allow_faster),
                    *[float(acceleration in safe) for acceleration in self._candidate_grid],
                ],
                dtype=np.float32,
            )
            return np.concatenate(
                (np.asarray(observation, dtype=np.float32).reshape(-1), game_features)
            )

        def reset(self, **kwargs):
            observation, info = self.env.reset(**kwargs)
            self.game_policy.reset()
            action = getattr(self.env.unwrapped.vehicle, "action", {}) or {}
            self._previous_fused_accel = float(action.get("acceleration", 0.0))
            self._previous_actual_accel = self._previous_fused_accel
            self._previous_yaw_rate = 0.0
            self._previous_residual_action = ResidualAction.NEUTRAL
            self._previous_intervened = False
            return self._augment_observation(observation), info

        def _execute_transition(self, wrapped_env, game_policy, residual):
            dt = 1.0 / float(self.env.unwrapped.config.get("policy_frequency", 1.0))
            environment_action = game_policy.act(
                wrapped_env,
                residual_action=residual,
                safety_projection=safety_projection,
            )
            command_info = dict(game_policy.last_info)
            target_accel = float(command_info["fused_target_accel"])
            heading_before = float(wrapped_env.unwrapped.vehicle.heading)
            observation, base_reward, terminated, truncated, info = wrapped_env.step(
                environment_action
            )
            actual_action = getattr(wrapped_env.unwrapped.vehicle, "action", {}) or {}
            actual_accel = float(actual_action.get("acceleration", 0.0))
            yaw_rate = angular_rate(
                heading_before,
                float(wrapped_env.unwrapped.vehicle.heading),
                dt,
            )
            observed_ttc = scene_front_ttc(build_scene(wrapped_env))
            safety_intervened = bool(command_info["longitudinal_safety_intervened"])
            gate_intervened = bool(command_info["residual_gate_intervened"])
            speed_after = float(wrapped_env.unwrapped.vehicle.speed)
            crashed = bool(wrapped_env.unwrapped.vehicle.crashed)
            shaped_reward, reward_components = shape_residual_reward(
                speed_after=speed_after,
                actual_accel=actual_accel,
                previous_actual_accel=self._previous_actual_accel,
                yaw_rate=yaw_rate,
                safety_intervened=safety_intervened,
                crashed=crashed,
                dt=dt,
                weights=reward_weights,
            )
            return {
                "observation": observation,
                "environment_reward": float(base_reward),
                "terminated": terminated,
                "truncated": truncated,
                "info": info,
                "command_info": command_info,
                "environment_action": environment_action,
                "target_accel": target_accel,
                "actual_accel": actual_accel,
                "yaw_rate": yaw_rate,
                "observed_ttc": observed_ttc,
                "safety_intervened": safety_intervened,
                "gate_intervened": gate_intervened,
                "shaped_reward": shaped_reward,
                "reward_components": reward_components,
                "dt": dt,
            }

        def step(self, action):
            residual_index = int(action)
            if not self.action_space.contains(residual_index):
                raise ValueError(f"invalid residual action: {action!r}")
            residual = ResidualAction(residual_index - 1)

            transition = self._execute_transition(self.env, self.game_policy, residual)
            observation = transition["observation"]
            terminated = transition["terminated"]
            truncated = transition["truncated"]
            info = transition["info"]
            command_info = transition["command_info"]
            environment_action = transition["environment_action"]
            target_accel = transition["target_accel"]
            actual_accel = transition["actual_accel"]
            yaw_rate = transition["yaw_rate"]
            observed_ttc = transition["observed_ttc"]
            safety_intervened = transition["safety_intervened"]
            gate_intervened = transition["gate_intervened"]
            reward_components = transition["reward_components"]
            shaped_reward = float(transition["shaped_reward"])
            dt = transition["dt"]

            reward = shaped_reward
            planned_jerk = abs(target_accel - self._previous_fused_accel) / max(dt, 1.0e-9)
            actual_jerk = abs(actual_accel - self._previous_actual_accel) / max(dt, 1.0e-9)
            switched = residual != self._previous_residual_action
            info.update(self.game_policy.last_info)
            info.update(
                residual_action=RESIDUAL_ACTION_NAMES[residual_index],
                effective_residual_action=command_info[
                    "rl_effective_residual_action"
                ],
                residual_action_index=residual_index,
                environment_action=environment_action,
                speed=float(self.env.unwrapped.vehicle.speed),
                longitudinal_safety_intervened=safety_intervened,
                residual_gate_intervened=gate_intervened,
                planned_abs_jerk=planned_jerk,
                actual_abs_jerk=actual_jerk,
                yaw_rate=yaw_rate,
                observed_front_ttc=observed_ttc,
                residual_action_switched=switched,
                environment_reward=transition["environment_reward"],
                reward_speed_tracking=reward_components["speed_tracking"],
                reward_jerk_penalty=reward_components["jerk_penalty"],
                reward_yaw_rate_penalty=reward_components["yaw_rate_penalty"],
                reward_safety_penalty=reward_components["safety_penalty"],
                reward_shaped=shaped_reward,
                reward_total=reward,
            )
            self._previous_fused_accel = target_accel
            self._previous_actual_accel = actual_accel
            self._previous_yaw_rate = yaw_rate
            self._previous_residual_action = residual
            self._previous_intervened = safety_intervened
            return self._augment_observation(observation), reward, terminated, truncated, info

    return GameResidualEnv(env)
