"""Visualize trained PPO+RSS policy in highway-env with pygame.

Usage:
    D:\\anaconda\\envs\\ppo_main\\python.exe ppo/visualize.py
    D:\\anaconda\\envs\\ppo_main\\python.exe ppo/visualize.py --density 1.5 --duration 60
    D:\\anaconda\\envs\\ppo_main\\python.exe ppo/visualize.py --seed 789 --fps 10
    D:\\anaconda\\envs\\ppo_main\\python.exe ppo/visualize.py --no-render

Controls:
    Space / Enter  =  pause / resume
    S              =  single-step (when paused)
    Q / Esc        =  quit
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym
import highway_env  # noqa: F401
from gymnasium.wrappers import FlattenObservation
from model_utils import find_model, resolve_model_path

# Terminal colors
RESET = "\033[0m"
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BLUE = "\033[94m"
BOLD = "\033[1m"
DIM = "\033[2m"

ACTION_NAMES = {0: "LEFT", 1: "IDLE", 2: "RIGHT", 3: "FASTER", 4: "SLOWER"}
SEP = "-" * 110


def run_visualization(model, env, fps: int = 15, seed: int = None):
    """Run PPO+RSS with pygame window + color-coded terminal HUD."""
    from stable_baselines3 import PPO

    model_obj = PPO.load(model, device="cpu")
    obs, _ = env.reset(seed=seed)

    step = 0
    paused = False
    crashed = False
    total_reward = 0.0
    speed_seq = []
    action_seq = []
    rss_count = 0
    ttc_seq = []

    print(BOLD + "=" * 110 + RESET)
    print(BOLD + "  PPO+RSS Policy — Live Visualization" + RESET)
    print(BOLD + "=" * 110 + RESET)
    print(f"  Model: {model}")
    print(f"  Controls: [Space/Enter]=pause  [S]=step  [Q/Esc]=quit")
    print(SEP)
    print(f"{'Step':>5s} {'Action':>8s} {'Speed':>7s} {'Lane':>5s} "
          f"{'Reward':>8s} {'TTC':>8s} {'Gap':>8s} {'RSS':>6s} {'Crashed':>8s}")
    print(SEP)

    try:
        while True:
            import msvcrt
            single_step = False
            if msvcrt.kbhit():
                ch = msvcrt.getch().lower()
                if ch in (b' ', b'\r'):
                    paused = not paused
                    print(f"\n  {YELLOW}[{'PAUSED' if paused else 'RESUMED'}]{RESET}")
                    if paused:
                        print(f"  Press [S] to single-step, [Space] to resume, [Q] to quit")
                elif ch == b's' and paused:
                    single_step = True
                elif ch in (b'q', b'\x1b'):
                    print(f"\n  {YELLOW}[QUIT by user]{RESET}")
                    break

            if paused and not single_step:
                time.sleep(0.05)
                continue

            action, _ = model_obj.predict(obs, deterministic=True)
            if isinstance(action, np.ndarray):
                action = int(action.item())
            else:
                action = int(action)

            obs, reward, terminated, truncated, env_info = env.step(action)
            total_reward += float(reward)
            step += 1

            speed = float(env.unwrapped.vehicle.speed)
            lane = env.unwrapped.vehicle.lane_index[2]
            ttc = float(env_info.get("rss_min_ttc", float("inf")))
            gap = float(env_info.get("rss_min_distance", float("inf")))
            rss = env_info.get("rss_intervened", False)

            speed_seq.append(speed)
            action_seq.append(action)
            ttc_seq.append(ttc if np.isfinite(ttc) else 99.0)
            if rss:
                rss_count += 1

            if env_info.get("crashed", False):
                crashed = True

            ttc_s = f"{ttc:.1f}" if np.isfinite(ttc) else "inf"
            gap_s = f"{gap:.1f}" if np.isfinite(gap) else "inf"
            rss_s = f"{RED}RSS{RESET}" if rss else "-"
            crash_s = f"{RED}YES{RESET}" if env_info.get("crashed", False) else "-"

            print(f"{step:5d} {ACTION_NAMES.get(action, '?'):>8s} {speed:6.1f}m/s {lane:5d} "
                  f"{reward:8.2f} {ttc_s:>8s} {gap_s:>8s} {rss_s:>6s} {crash_s:>8s}")

            if terminated or truncated:
                break

            time.sleep(1.0 / fps)

    except KeyboardInterrupt:
        pass

    env.close()

    if not speed_seq:
        return

    total = len(speed_seq)
    avg_speed = np.mean(speed_seq) if speed_seq else 0.0
    avg_ttc = np.mean([t for t in ttc_seq if t < 99.0]) if ttc_seq else float("inf")
    min_ttc = np.min(ttc_seq) if ttc_seq else float("inf")
    lc_count = sum(1 for a in action_seq if a in (0, 2))

    print(SEP)
    print(BOLD + "  EPISODE SUMMARY" + RESET)
    print(SEP)
    print(f"  Steps:           {step}")
    print(f"  Crashed:         {RED + 'YES' if crashed else GREEN + 'NO'}{RESET}")
    print(f"  Avg Speed:       {avg_speed:.1f} m/s")
    print(f"  Avg TTC:         {avg_ttc:.1f}s")
    print(f"  Min TTC:         {min_ttc:.1f}s")
    print(f"  LC Actions:      {lc_count}")
    print(f"  RSS Intervened:  {rss_count} ({rss_count/max(total,1):.1%})")
    print(f"  Total Reward:    {total_reward:.1f}")
    print()
    print(f"  Action Distribution:")
    for a in range(5):
        cnt = action_seq.count(a)
        print(f"    {ACTION_NAMES[a]:>8s}: {cnt:4d} ({cnt/max(total,1):5.1%})")
    print(SEP)


def main():
    parser = argparse.ArgumentParser(description="Visualize PPO+RSS policy in highway-env")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to trained PPO model .zip (auto-detect if omitted)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Model seed (default: 42)")
    parser.add_argument("--experiment", type=str, default="our_method",
                        help="Experiment name used for automatic model lookup")
    parser.add_argument("--env-seed", type=int, default=None,
                        help="Environment random seed")
    parser.add_argument("--vehicles", type=int, default=20,
                        help="Number of vehicles")
    parser.add_argument("--duration", type=int, default=40,
                        help="Episode duration in seconds")
    parser.add_argument("--density", type=float, default=1.2,
                        help="Vehicle density (0.8=sparse, 1.2=medium, 1.5=dense)")
    parser.add_argument("--fps", type=int, default=12,
                        help="Display FPS")
    parser.add_argument("--no-render", action="store_true",
                        help="Disable pygame window (terminal-only)")
    args = parser.parse_args()

    model_path = str(
        resolve_model_path(args.model)
        if args.model
        else find_model(args.experiment, args.seed)
    )
    env_seed = args.env_seed if args.env_seed is not None else args.seed

    print(f"PPO Model: {model_path}")
    print(f"Config: density={args.density}, vehicles={args.vehicles}, "
          f"duration={args.duration}s")
    print()

    env_config = {
        "observation": {
            "type": "Kinematics",
            "vehicles_count": args.vehicles,
            "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
            "absolute": False,
        },
        "action": {
            "type": "DiscreteMetaAction",
            "target_speeds": [0, 5, 10, 15, 20, 25, 30],
        },
        "lanes_count": 4,
        "vehicles_count": args.vehicles,
        "vehicles_density": args.density,
        "duration": args.duration,
        "simulation_frequency": 8,
        "policy_frequency": 4,
        "collision_reward": -5.0,
        "normalize_reward": True,
        "offroad_terminal": True,
    }

    from config import RSS_CONFIG
    from rss import RSSConfig as _RSSConfig, RSSSafetyWrapper

    base_env = gym.make(
        "highway-fast-v0",
        config=env_config,
        render_mode="human" if not args.no_render else None,
    )
    rss_env = RSSSafetyWrapper(base_env, rss_config=_RSSConfig(**RSS_CONFIG))
    env = FlattenObservation(rss_env)

    run_visualization(model_path, env, fps=args.fps, seed=env_seed)


if __name__ == "__main__":
    main()
