"""Compare game/FSM against a keep-lane baseline on matched highway-env seeds."""

import argparse
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adapters.highway_env import HighwayGamePolicy, build_scene
from core import GameRlLongitudinalFusion, Maneuver, ResidualAction, StackelbergLaneChange


@dataclass(frozen=True)
class EpisodeMetrics:
    policy: str
    seed: int
    density: float
    collision: bool
    mean_speed: float
    lane_changes: int
    lane_change_requests: int
    unsafe_decision_fraction: float
    minimum_ttc: float | None
    reward: float


def make_env(density: float):
    import gymnasium as gym
    import highway_env  # noqa: F401

    return gym.make(
        "highway-v0",
        config={
            "action": {"type": "DiscreteMetaAction", "longitudinal": True, "lateral": True},
            "lanes_count": 4,
            "vehicles_count": 35,
            "vehicles_density": density,
            "duration": 40,
            "policy_frequency": 2,
            "simulation_frequency": 15,
            "normalize_reward": False,
        },
    )


def run_episode(policy_name: str, seed: int, density: float) -> EpisodeMetrics:
    env = make_env(density)
    policy = HighwayGamePolicy()
    baseline_solver = StackelbergLaneChange()
    baseline_fusion = GameRlLongitudinalFusion()
    speeds: list[float] = []
    ttc_values: list[float] = []
    reward_sum = 0.0
    lane_changes = 0
    lane_change_requests = 0
    unsafe_decisions = 0
    decision_steps = 0
    try:
        env.reset(seed=seed)
        policy.reset()
        baseline_fusion.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            if policy_name == "game":
                action = policy.act(env)
                value = policy.last_info["min_predicted_ttc"]
                if value != float("inf"):
                    ttc_values.append(float(value))
                lane_changes += int(action in (0, 2))
                lane_change_requests += int(policy.last_info["game_maneuver"] != "KEEP")
                unsafe_decisions += int(not policy.last_info["game_safe"])
                decision_steps += 1
            else:
                scene = build_scene(env)
                decision = baseline_solver.solve(scene)
                keep = decision.scores[Maneuver.KEEP]
                longitudinal = baseline_fusion.select(
                    decision,
                    ResidualAction.NEUTRAL,
                    maneuver=Maneuver.KEEP,
                    dt=1.0 / float(env.unwrapped.config["policy_frequency"]),
                    observed_accel=scene.ego.accel,
                )
                actions = env.unwrapped.action_type.actions_indexes
                action = (
                    actions["FASTER"]
                    if longitudinal.target_accel > 0.5
                    else actions["SLOWER"]
                    if longitudinal.target_accel < -0.5
                    else actions["IDLE"]
                )
                if keep.min_ttc != float("inf"):
                    ttc_values.append(float(keep.min_ttc))
                unsafe_decisions += int(not keep.safe)
                decision_steps += 1
            _, reward, terminated, truncated, _ = env.step(action)
            reward_sum += float(reward)
            speeds.append(float(env.unwrapped.vehicle.speed))
        return EpisodeMetrics(
            policy=policy_name,
            seed=seed,
            density=density,
            collision=bool(env.unwrapped.vehicle.crashed),
            mean_speed=statistics.fmean(speeds) if speeds else 0.0,
            lane_changes=lane_changes,
            lane_change_requests=lane_change_requests,
            unsafe_decision_fraction=unsafe_decisions / decision_steps if decision_steps else 0.0,
            minimum_ttc=min(ttc_values) if ttc_values else None,
            reward=reward_sum,
        )
    finally:
        env.close()


def aggregate(rows: list[EpisodeMetrics]) -> dict[str, dict[str, float | None]]:
    output = {}
    for name in ("game", "longitudinal_only"):
        subset = [row for row in rows if row.policy == name]
        finite_ttc = [row.minimum_ttc for row in subset if row.minimum_ttc is not None]
        output[name] = {
            "episodes": len(subset),
            "collision_rate": statistics.fmean(float(row.collision) for row in subset),
            "mean_speed": statistics.fmean(row.mean_speed for row in subset),
            "mean_lane_changes": statistics.fmean(row.lane_changes for row in subset),
            "mean_lane_change_requests": statistics.fmean(row.lane_change_requests for row in subset),
            "mean_unsafe_decision_fraction": statistics.fmean(row.unsafe_decision_fraction for row in subset),
            "minimum_ttc": min(finite_ttc) if finite_ttc else None,
            "mean_reward": statistics.fmean(row.reward for row in subset),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1011])
    parser.add_argument("--densities", type=float, nargs="+", default=[0.7, 1.0, 1.3])
    parser.add_argument("--json", type=Path, default=ROOT / "runs/validation/highway_validation.json")
    args = parser.parse_args()
    rows = [
        run_episode(policy, seed, density)
        for density in args.densities
        for seed in args.seeds
        for policy in ("game", "longitudinal_only")
    ]
    result = {"episodes": [asdict(row) for row in rows], "aggregate": aggregate(rows)}
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
