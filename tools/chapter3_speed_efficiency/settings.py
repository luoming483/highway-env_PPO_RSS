"""Chapter 3 exploration: RL adaptive weight tuning for speed & efficiency."""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "chapter3_speed_efficiency"

CONFIG = dict(
    experiment_id="chapter3_speed_efficiency_v1",
    date="2026-12-02",
    goal="Improve lane-change speed tracking and travel efficiency via simple [64,64] PPO weight adaptation while keeping jerk and safety well-behaved",
    # Base Chapter 2 weights: w_v=1.0, w_a=0.15, w_j=0.20
    base_weights=[1.0, 0.15, 0.20],
    # Symmetric log-scale action mapping: w_i = w_{i,0} * 2^(u_i), u_i in [-1, 1] -> [0.5x, 2.0x]
    log_bound=math.log(2.0),
    weight_ratio_limits=[0.5, 2.0],
    observations=16,
    actions=3,
    scenarios={
        "S1": {"rv": [18.0, 21.0], "gap": [35.0, 45.0]},
        "S2": {"rv": [23.0, 27.0], "gap": [35.0, 45.0]},
        "S3": {"rv": [18.0, 21.0], "gap": [18.0, 25.0]},
        "S4": {"rv": [23.0, 27.0], "gap": [18.0, 25.0]},
    },
    front_speed_range=[14.0, 17.0],
    desired_speed=25.0,
    episode_seconds=30.0,
    episode_distance=200.0,
    dt_sample=0.2,
    # Balanced time-integral reward (each 0.2 s sample weighted by dt=0.2 s)
    reward=dict(
        speed_scale=5.0,
        accel_scale=3.0,
        jerk_scale=1.0,
        speed_clip=2.0,
        accel_clip=1.5,
        jerk_clip=5.0,
        ttc_soft=3.5,
        gap_soft=8.0,
        safety_clip=1.0,
        lambda_v=1.0,       # Speed tracking efficiency ((25 - v)/5)^2
        lambda_time=0.15,   # Travel-time cost per second
        lambda_a=0.10,      # Acceleration effort (a/3)^2
        lambda_j=1.20,      # True trajectory jerk smoothness j^2 (aligned with Chapter 2 diff(a)/dt)
        lambda_safe=4.0,    # Caution buffer near hard safety limits (TTC<3.5s, gap<8m)
        lambda_delta=0.02,  # Temporal weight smoothness ||u_t - u_{t-1}||^2 / 3 (t >= 1)
    ),
    # Simple lightweight PPO configuration
    train_seeds=[0, 1, 2],
    total_timesteps=65536,  # 32 rollouts x 2048 steps (~7200 episodes/seed)
    n_envs=4,
    n_steps=512,
    batch_size=256,
    n_epochs=10,
    learning_rate=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.005,
    net_arch=[64, 64],
    # Fresh unexposed seed splits
    development_seeds=list(range(2600, 2608)),   # 4 x 8 = 32 dev cases
    evaluation_seeds=list(range(2700, 2730)),    # 4 x 30 = 120 nominal test cases
    shift_seeds=list(range(2800, 2820)),         # 4 x 20 = 80 shift test cases
    static_action_grid=[-1.0, 0.0, 1.0],         # 3^3 = 27 static candidates in [0.5x, 2.0x]
    shift="initial rear speed +2 m/s, rear gap -3 m, current front speed -1 m/s; dynamics and safety unchanged",
    methods=["C0", "F", "Afreeze", "L"],
    criteria=dict(
        alpha=0.05,
        other_metric_max_increase=0.05,
        holm_family="24 tests: 2 suites (nominal, shift) x 3 references (C0, F, Afreeze) x 4 metrics (e_v_rms, jerk_rms, min_ttc, min_gap)",
        primary="Speed error (efficiency) or jerk significantly improved (mean & Wilcoxon rank sum), neither mean >5% worse, min_ttc and min_gap not significantly degraded",
    ),
    no_seed_selection=True,
    no_checkpoint_selection=True,
    no_smoothing=True,
)

R = CONFIG["reward"]
STEP_ORDINARY_COST_BOUND = (
    R["lambda_v"] * (R["speed_clip"] ** 2)
    + R["lambda_time"]
    + R["lambda_a"] * (R["accel_clip"] ** 2)
    + R["lambda_j"] * (R["jerk_clip"] ** 2)
    + R["lambda_safe"] * 2.0 * (R["safety_clip"] ** 2)
    + R["lambda_delta"] * 4.0
)
FAIL_PENALTY = math.ceil((30.0 * STEP_ORDINARY_COST_BOUND + 1.0) / (CONFIG["gamma"] ** 29))
CONFIG["per_step_cost_bound"] = STEP_ORDINARY_COST_BOUND
CONFIG["failure_terminal_penalty"] = FAIL_PENALTY


def prepare():
    for sub in ["config", "src", "logs", "data", "figs", "tables", "qa"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
