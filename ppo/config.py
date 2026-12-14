"""Configuration for a PPO policy that only selects longitudinal residuals."""

ENV_ID = "highway-v0"
ARCHITECTURE_ID = "game_residual_v12_trajectory_comfort_budget"
ENV_CONFIG = {
    "action": {
        "type": "DiscreteMetaAction",
        "longitudinal": True,
        "lateral": False,
    },
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 8,
        "features": ["presence", "x", "y", "vx", "vy"],
        "normalize": True,
    },
    "lanes_count": 4,
    "vehicles_count": 35,
    "duration": 40,
    "policy_frequency": 2,
    "simulation_frequency": 15,
    "collision_reward": -5.0,
    "right_lane_reward": 0.0,
    "lane_change_reward": 0.0,
    "high_speed_reward": 0.4,
    "normalize_reward": False,
}

# PPO observes exactly these three actions after GameResidualEnv wraps the
# underlying simulator. It never sees highway-env's lateral action IDs.
RESIDUAL_ACTIONS = ("SLOWER_RESIDUAL", "NEUTRAL_RESIDUAL", "FASTER_RESIDUAL")

# Residual learning trades a small amount of speed for lower longitudinal jerk
# and yaw rate. The raw highway-env reward is diagnostic only.
RESIDUAL_REWARD_CONFIG = {
    "speed_tracking_weight": 1.0,
    "jerk_weight": 0.25,
    "jerk_scale": 1.5,
    "yaw_rate_weight": 0.15,
    "yaw_rate_scale": 0.15,
    "safety_intervention_weight": 0.20,
    "collision_weight": 5.0,
    "desired_speed": 25.0,
}

# A pilot model may proceed to the expensive multi-seed run only when it is
# non-degenerate, safe, and buys measurable comfort with at most 0.5 m/s loss.
PILOT_ACCEPTANCE = {
    "maximum_collision_rate_increase": 0.0,
    "maximum_minimum_ttc_decrease": 0.0,
    "maximum_mean_speed_decrease": 0.50,
    "minimum_mean_jerk_reduction_fraction": 0.05,
    "minimum_p95_jerk_reduction_fraction": 0.05,
    "minimum_mean_yaw_rate_reduction_fraction": 0.05,
    "maximum_intervention_fraction": 0.15,
    "minimum_non_neutral_action_fraction": 0.05,
}

PPO_CONFIG = {
    "learning_rate": 3e-4,
    "n_steps": 1024,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.02,
    "max_grad_norm": 0.5,
    "policy_kwargs": {"net_arch": [128, 128]},
}
