"""Visualize Stackelberg expert behavior in highway-env with pygame.

Usage:
    D:\\anaconda\\envs\\ppo_main\\python.exe stackelberg/visualize.py
    D:\\anaconda\\envs\\ppo_main\\python.exe stackelberg/visualize.py --density 1.5 --duration 60
    D:\\anaconda\\envs\\ppo_main\\python.exe stackelberg/visualize.py --seed 789 --fps 10
    D:\\anaconda\\envs\\ppo_main\\python.exe stackelberg/visualize.py --render console  # rich dashboard
    D:\\anaconda\\envs\\ppo_main\\python.exe stackelberg/visualize.py --no-render

Controls (pygame mode):
    Space / Enter  =  pause / resume
    S              =  single-step (when paused)
    Q / Esc        =  quit
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np

from stackelberg import GameConfig, StackelbergExpert

# Terminal colors
RESET = "\033[0m"
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BLUE = "\033[94m"
BOLD = "\033[1m"
DIM = "\033[2m"

FSM_COLOR = {
    "LANE_KEEPING": GREEN,
    "LC_PREPARATION": YELLOW,
    "LC_EXECUTION": CYAN,
    "STATE_RECOVERY": BLUE,
}

ACTION_NAMES = {0: "LEFT", 1: "IDLE", 2: "RIGHT", 3: "FASTER", 4: "SLOWER"}
SEP = "-" * 130


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def run_pygame(env_config, game_config, fps: int = 12, seed: int = None):
    """Stackelberg expert with pygame window + one-line-per-step terminal HUD."""
    env = gym.make("highway-fast-v0", config=env_config, render_mode="human")
    expert = StackelbergExpert(game_config)

    obs, _ = env.reset(seed=seed)
    expert.reset()

    step = 0
    paused = False
    crashed = False
    fsm_seq = []
    speed_seq = []
    action_seq = []
    lateral_seq = []
    ttc_seq = []
    cost_imp_seq = []

    print(BOLD + "=" * 130 + RESET)
    print(BOLD + "  Stackelberg Expert — Live Visualization" + RESET)
    print(BOLD + "=" * 130 + RESET)
    print(f"  Controls: [Space/Enter]=pause  [S]=step  [Q/Esc]=quit")
    print(SEP)
    print(f"{'Step':>5s} {'Action':>8s} {'FSM State':>16s} {'Speed':>7s} "
          f"{'Lane':>5s} {'Lat':>4s} {'CostImp':>8s} {'TTC':>8s} "
          f"{'HV Style':>12s} {'Crashed':>8s}  Reason")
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

            action, info = expert.decide(env, dt=0.25)
            obs, reward, terminated, truncated, env_info = env.step(action)
            step += 1

            speed = float(env.unwrapped.vehicle.speed)
            lane = env.unwrapped.vehicle.lane_index[2]
            fsm_state = info.get("fsm_state", "?")
            lateral = info.get("game_lateral", 0)
            lat_s = {-1: "L", 0: "S", 1: "R"}.get(lateral, "?")
            cost_imp = info.get("game_cost_improvement", 0)
            ttc = info.get("min_ttc", float("inf"))
            hv_style = info.get("game_hv_style", "?")

            fsm_seq.append(fsm_state)
            speed_seq.append(speed)
            action_seq.append(action)
            lateral_seq.append(lateral)
            ttc_seq.append(ttc if np.isfinite(ttc) else 99.0)
            cost_imp_seq.append(cost_imp)

            if env_info.get("crashed", False):
                crashed = True

            fsm_c = FSM_COLOR.get(fsm_state, RESET)
            ttc_s = f"{ttc:.1f}" if np.isfinite(ttc) else "inf"
            crash_s = f"{RED}YES{RESET}" if env_info.get("crashed", False) else "-"

            print(f"{step:5d} {ACTION_NAMES.get(action, '?'):>8s} {fsm_c}{fsm_state:>16s}{RESET} "
                  f"{speed:6.1f}m/s {lane:5d} {lat_s:>4s} {cost_imp:8.3f} {ttc_s:>8s} "
                  f"{hv_style:>12s} {crash_s:>8s}  {info.get('fsm_reason', '')[:40]}")

            if terminated or truncated:
                break

            time.sleep(1.0 / fps)

    except KeyboardInterrupt:
        pass

    env.close()

    if not fsm_seq:
        return

    total = len(fsm_seq)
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
    print()
    print(f"  FSM State Distribution:")
    for state in ["LANE_KEEPING", "LC_PREPARATION", "LC_EXECUTION", "STATE_RECOVERY"]:
        cnt = fsm_seq.count(state)
        bar = "=" * int(30 * cnt / max(total, 1))
        color = FSM_COLOR.get(state, RESET)
        print(f"    {color}{state:>16s}{RESET}: {cnt:4d} ({cnt/max(total,1):5.1%})  {color}{bar}{RESET}")
    print()
    print(f"  Action Distribution:")
    for a in range(5):
        cnt = action_seq.count(a)
        print(f"    {ACTION_NAMES[a]:>8s}: {cnt:4d} ({cnt/max(total,1):5.1%})")
    print(SEP)


def run_console(env_config, game_config, seed: int = None):
    """Console-only mode with rich diagnostic dashboard (one full screen per step)."""
    env = gym.make("highway-fast-v0", config=env_config)
    expert = StackelbergExpert(game_config)

    obs, _ = env.reset(seed=seed)
    expert.reset()
    done = False
    step = 0
    auto_steps = 0

    clear_screen()
    print(BOLD + "Stackelberg Expert — Console Dashboard" + RESET)
    print("Controls: Enter=step, 'a'=auto-run 50, 'q'=quit")
    input("Press Enter to start...")

    while not done:
        if auto_steps > 0:
            auto_steps -= 1
            time.sleep(0.1)
        else:
            cmd = input().strip().lower()
            if cmd == "a":
                auto_steps = 50
                continue
            elif cmd == "q":
                break

        action, info = expert.decide(env, dt=0.25)
        obs, reward, terminated, truncated, env_info = env.step(action)
        done = terminated or truncated
        step += 1

        fsm_state = info.get("fsm_state", "?")
        fsm_c = FSM_COLOR.get(fsm_state, RESET)
        lat = {-1: "LEFT", 0: "STAY", 1: "RIGHT"}.get(info.get("game_lateral", 0), "?")
        ttc = info.get("min_ttc", float("inf"))
        ttc_c = GREEN if np.isfinite(ttc) and ttc > 3.0 else (YELLOW if np.isfinite(ttc) and ttc > 1.5 else RED)

        clear_screen()
        print(BOLD + "=" * 80 + RESET)
        print(f"  {BOLD}Stackelberg Expert — Step {step}{RESET}")
        print(f"  Action: {YELLOW}{info.get('action_label', '?')}{RESET}"
              f"  |  FSM: {fsm_c}{fsm_state}{RESET}"
              f"  |  Crashed: {RED if env_info.get('crashed') else GREEN}{env_info.get('crashed', False)}{RESET}")
        print("=" * 80)
        print()
        print(f"  {BOLD}--- FSM ---{RESET}")
        print(f"  State:           {fsm_c}{fsm_state}{RESET}")
        print(f"  Time in state:   {info.get('fsm_time_in_state', 0):.2f}s")
        print(f"  Cooldown left:   {info.get('fsm_cooldown_remaining', 0):.2f}s")
        print(f"  Reason:          {DIM}{info.get('fsm_reason', '')}{RESET}")
        print(f"  Game overridden: {RED if info.get('fsm_game_overridden') else GREEN}{info.get('fsm_game_overridden', False)}{RESET}")
        print()
        print(f"  {BOLD}--- Stackelberg Game ---{RESET}")
        print(f"  Lateral choice:     {lat}")
        print(f"  Optimal accel:      {info.get('game_optimal_accel', 0):+.2f} m/s²")
        print(f"  Cost (orig lane):   {info.get('game_cost_original', 0):.3f}")
        print(f"  Cost (target lane): {info.get('game_cost_target', 0):.3f}")
        impr = info.get("game_cost_improvement", 0)
        print(f"  Improvement:        {GREEN if impr > 0 else RED}{impr:+.3f}{RESET}")
        print(f"  Candidates:         {info.get('game_candidates', 0)}")
        print()
        print(f"  {BOLD}--- HV (Target Lane Follower) ---{RESET}")
        print(f"  Driving style:   {info.get('game_hv_style', '?')}")
        print(f"  Predicted speed: {info.get('game_hv_speed', 0):.1f} m/s")
        print()
        print(f"  {BOLD}--- Safety ---{RESET}")
        print(f"  Min TTC:  {ttc_c}{ttc:.2f}s{RESET}" if np.isfinite(ttc) else "  Min TTC:  inf")
        print(f"  Min gap:  {info.get('min_gap', 0):.2f}m")
        print()
        print(DIM + "=" * 80 + RESET)

    env.close()
    print(f"\nDone. Steps: {step}, Crashed: {env_info.get('crashed', False) if env_info else '?'}")


def main():
    parser = argparse.ArgumentParser(description="Visualize Stackelberg Expert in highway-env")
    parser.add_argument("--render", type=str, default="human",
                        choices=["human", "console"],
                        help="Render mode: human (pygame), console (rich dashboard)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    parser.add_argument("--vehicles", type=int, default=20,
                        help="Max number of vehicles")
    parser.add_argument("--duration", type=int, default=40,
                        help="Episode duration (seconds)")
    parser.add_argument("--lanes", type=int, default=4,
                        help="Number of lanes")
    parser.add_argument("--density", type=float, default=1.2,
                        help="Vehicle density (0.8=sparse, 1.2=medium, 1.5=dense)")
    parser.add_argument("--fps", type=int, default=12,
                        help="Display FPS")
    parser.add_argument("--no-render", action="store_true",
                        help="Disable pygame window (terminal-only)")
    args = parser.parse_args()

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
        "lanes_count": args.lanes,
        "vehicles_count": args.vehicles,
        "vehicles_density": args.density,
        "duration": args.duration,
        "simulation_frequency": 8,
        "policy_frequency": 4,
        "collision_reward": -5.0,
        "normalize_reward": True,
        "offroad_terminal": True,
    }

    if args.no_render and args.render == "human":
        args.render = "console"

    game_config = GameConfig()

    if args.render == "console":
        run_console(env_config, game_config, seed=args.seed)
    else:
        run_pygame(env_config, game_config, fps=args.fps, seed=args.seed)


if __name__ == "__main__":
    main()
