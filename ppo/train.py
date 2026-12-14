"""Train the optional PPO longitudinal speed controller."""

import argparse
import copy
import json
from pathlib import Path

from ppo.config import (
    ARCHITECTURE_ID,
    ENV_CONFIG,
    ENV_ID,
    PPO_CONFIG,
    RESIDUAL_REWARD_CONFIG,
)
from ppo.residual_env import wrap_game_residual


def make_env(
    seed: int = 42,
    safety: bool = True,
    monitor_file: Path | None = None,
    quick: bool = False,
):
    import gymnasium as gym
    import highway_env  # noqa: F401 -- registers environments
    from stable_baselines3.common.monitor import Monitor

    env_config = copy.deepcopy(ENV_CONFIG)
    if quick:
        env_config.update(simulation_frequency=5, vehicles_count=20, duration=30)
    # The simulator must accept lateral actions so the game/FSM can issue them.
    # GameResidualEnv immediately replaces the public action space with
    # Discrete(3), so PPO itself never receives lateral authority.
    env_config["action"]["lateral"] = True
    env = gym.make(ENV_ID, config=env_config)
    env = wrap_game_residual(
        env,
        safety_projection=safety,
        reward_config=RESIDUAL_REWARD_CONFIG,
    )
    env.reset(seed=seed)
    if monitor_file is not None:
        monitor_file.parent.mkdir(parents=True, exist_ok=True)
        env = Monitor(
            env,
            filename=str(monitor_file),
            info_keywords=(
                "crashed",
                "speed",
                "longitudinal_safety_intervened",
                "residual_gate_intervened",
                "rl_residual_action",
                "rl_effective_residual_action",
                "fused_target_accel",
                "longitudinal_speed_reference",
                "planned_abs_jerk",
                "actual_abs_jerk",
                "yaw_rate",
                "observed_front_ttc",
                "environment_reward",
                "reward_speed_tracking",
                "reward_jerk_penalty",
                "reward_yaw_rate_penalty",
                "reward_safety_penalty",
                "reward_total",
            ),
        )
    return env


def train(
    total_timesteps: int,
    seed: int,
    output: Path,
    safety: bool = True,
    quick: bool = False,
) -> Path:
    from stable_baselines3 import PPO

    output.parent.mkdir(parents=True, exist_ok=True)
    monitor_file = output.parent / "training.monitor.csv"
    env = make_env(seed, safety, monitor_file, quick)
    try:
        model_config = copy.deepcopy(PPO_CONFIG)
        if quick:
            model_config.update(n_steps=512, batch_size=64, n_epochs=5)
            model_config["policy_kwargs"] = {"net_arch": [64, 64]}
        model = PPO(
            "MlpPolicy",
            env,
            seed=seed,
            verbose=1,
            tensorboard_log=str(output.parent / "tb"),
            **model_config,
        )
        model.learn(total_timesteps=total_timesteps, progress_bar=False)
        model.save(str(output))
        metadata = {
            "architecture": ARCHITECTURE_ID,
            "lateral_authority": "game_fsm_only",
            "ppo_actions": ["SLOWER_RESIDUAL", "NEUTRAL_RESIDUAL", "FASTER_RESIDUAL"],
            "safety_projection": safety,
            "observation": "flattened_kinematics_plus_game_context_candidate_mask_acceleration_yaw_rate_history_and_residual_eligibility",
            "reward_config": RESIDUAL_REWARD_CONFIG,
            "training_objective": "trajectory_speed_budget_with_jerk_and_yaw_rate_comfort",
            "longitudinal_execution": "persistent_continuous_target_speed_reference",
            "seed": seed,
            "timesteps": total_timesteps,
            "quick": quick,
        }
        output.with_suffix(".metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    finally:
        env.close()
    return output.with_suffix(".zip")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/longitudinal_ppo"))
    parser.add_argument(
        "--no-safety",
        action="store_true",
        help="Simulation-only ablation: disable safe-candidate projection.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use a reduced-fidelity training environment; never label it as a final result.",
    )
    args = parser.parse_args()
    print(train(args.timesteps, args.seed, args.output, not args.no_safety, args.quick))


if __name__ == "__main__":
    main()
