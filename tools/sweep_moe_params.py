"""MoE Hyperparameter Sweep for gate + FSM safety thresholds.

Grid search across key hyperparameters, evaluating:
    - avg_speed, blocked_ratio, lc_count, crashed
    - expert distribution (stackelberg / ppo_rss / rss_emergency)
    - overtakes (new metric: successful passes of slower front vehicles)

Usage:
    D:\\anaconda\\envs\\ppo_main\\python.exe tools/sweep_moe_params.py
    D:\\anaconda\\envs\\ppo_main\\python.exe tools/sweep_moe_params.py --quick
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from moe_hybrid import HybridExpert, MoEGate, make_env
from model_utils import find_model
from scene_utils import check_ego_blocked

# Grid configs
PARAM_GRID = [
    # TTC emergency threshold
    {"name": "ttc_2.0", "ttc_emergency": 2.0},
    {"name": "ttc_2.5", "ttc_emergency": 2.5},
    {"name": "ttc_3.0", "ttc_emergency": 3.0},
    {"name": "ttc_3.5", "ttc_emergency": 3.5},
    {"name": "ttc_4.0", "ttc_emergency": 4.0},
    # Density-adaptive cost thresholds
    {"name": "cost_010", "cost_thresholds": {"sparse": 0.10, "medium": 0.08, "dense": 0.03}},
    {"name": "cost_015", "cost_thresholds": {"sparse": 0.15, "medium": 0.10, "dense": 0.05}},
    {"name": "cost_baseline", "cost_thresholds": {"sparse": 0.20, "medium": 0.10, "dense": 0.05}},
    {"name": "cost_025", "cost_thresholds": {"sparse": 0.25, "medium": 0.12, "dense": 0.08}},
    # Hysteresis
    {"name": "hyst_4", "hysteresis": 4},
    {"name": "hyst_8", "hysteresis": 8},
    {"name": "hyst_12", "hysteresis": 12},
    # Blocked threshold
    {"name": "blk_2", "blocked_threshold": 2},
    {"name": "blk_3", "blocked_threshold": 3},
    {"name": "blk_5", "blocked_threshold": 5},
    # Rescue cooldown
    {"name": "cool_1", "rescue_cooldown": 1},
    {"name": "cool_3", "rescue_cooldown": 3},
    {"name": "cool_5", "rescue_cooldown": 5},
    # Combined best-guess
    {"name": "aggro",
     "ttc_emergency": 2.5,
     "cost_thresholds": {"sparse": 0.12, "medium": 0.08, "dense": 0.03},
     "hysteresis": 10, "blocked_threshold": 2, "rescue_cooldown": 2},
    {"name": "safe",
     "ttc_emergency": 3.5,
     "cost_thresholds": {"sparse": 0.25, "medium": 0.15, "dense": 0.08},
     "hysteresis": 6, "blocked_threshold": 5, "rescue_cooldown": 4},
    {"name": "balanced",
     "ttc_emergency": 3.0,
     "cost_thresholds": {"sparse": 0.18, "medium": 0.08, "dense": 0.03},
     "hysteresis": 8, "blocked_threshold": 3, "rescue_cooldown": 2},
]

QUICK_GRID = [
    {"name": "ttc_2.5", "ttc_emergency": 2.5},
    {"name": "ttc_3.0", "ttc_emergency": 3.0},
    {"name": "ttc_3.5", "ttc_emergency": 3.5},
    {"name": "hyst_4", "hysteresis": 4},
    {"name": "hyst_8", "hysteresis": 8},
    {"name": "hyst_12", "hysteresis": 12},
    {"name": "aggro",
     "ttc_emergency": 2.5,
     "cost_thresholds": {"sparse": 0.12, "medium": 0.08, "dense": 0.03},
     "hysteresis": 10, "blocked_threshold": 2, "rescue_cooldown": 2},
]

DENSITY_CONFIGS = {
    "sparse": {"vehicles": 10, "density": 0.8},
    "medium": {"vehicles": 15, "density": 1.2},
    "dense":  {"vehicles": 25, "density": 1.8},
}
DENSITIES = ["sparse", "medium", "dense"]
SEEDS = [42, 123, 456, 789, 1024]
STEPS_PER_EP = 200


@dataclass
class EvalResult:
    param_name: str
    density: str
    seed: int
    steps: int = 0
    crashed: bool = False
    avg_speed: float = 0.0
    blocked_ratio: float = 0.0
    lc_count: int = 0
    overtakes: int = 0
    min_ttc: float = float("inf")
    expert_dist: Dict[str, float] = field(default_factory=dict)
    actions: Dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "param": self.param_name, "density": self.density, "seed": self.seed,
            "steps": self.steps, "crashed": self.crashed,
            "avg_speed": self.avg_speed, "blocked_ratio": self.blocked_ratio,
            "lc_count": self.lc_count, "overtakes": self.overtakes,
            "min_ttc": self.min_ttc if np.isfinite(self.min_ttc) else None,
            "expert_dist": self.expert_dist, "actions": self.actions,
        }


def build_hybrid(model_path: str, params: dict) -> HybridExpert:
    """Build HybridExpert with overridden MoE gate parameters."""
    gate_kwargs = {}
    for k in ("ttc_emergency", "hysteresis", "rescue_cooldown"):
        key_map = {"hysteresis": "hysteresis_steps", "rescue_cooldown": "rescue_cooldown_steps"}
        mk = key_map.get(k, k)
        if k in params:
            gate_kwargs[mk] = params[k]

    gate = MoEGate(**gate_kwargs)

    if "cost_thresholds" in params:
        gate.COST_THRESHOLDS = params["cost_thresholds"]

    hybrid = HybridExpert(ppo_model_path=model_path, gate=gate)

    if "blocked_threshold" in params:
        hybrid._blocked_threshold = params["blocked_threshold"]

    return hybrid


def evaluate_one(model_path: str, param_set: dict, density_key: str, seed: int) -> EvalResult:
    """Evaluate a single (param_set, density, seed) combination."""
    density_cfg = DENSITY_CONFIGS[density_key]
    base_env, flat_env = make_env(
        vehicles=density_cfg["vehicles"],
        duration=40, density=density_cfg["density"],
        seed=seed, render=False,
    )

    hybrid = build_hybrid(model_path, param_set)
    obs, _ = flat_env.reset(seed=seed)
    hybrid.reset()

    result = EvalResult(param_name=param_set["name"], density=density_key, seed=seed)

    speeds, actions_list = [], []
    blocked_steps, lc_count, overtakes = 0, 0, 0
    min_ttc = float("inf")
    actions = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    crashed = False

    ego = base_env.unwrapped.vehicle
    road = base_env.unwrapped.road
    prev_front_id = None
    prev_front_gap = None

    for _ in range(STEPS_PER_EP):
        action, info = hybrid.decide(base_env, obs, dt=0.25)
        obs, reward, terminated, truncated, env_info = flat_env.step(action)

        speeds.append(info["scene_ego_speed"])
        actions[action] = actions.get(action, 0) + 1
        actions_list.append(action)
        if action in (0, 2):
            lc_count += 1

        if check_ego_blocked(base_env)[0]:
            blocked_steps += 1

        ttc = info.get("scene_min_ttc", float("inf"))
        if np.isfinite(ttc) and ttc < min_ttc:
            min_ttc = ttc

        # Overtake detection
        ego_lane = ego.lane_index
        front, _ = road.neighbour_vehicles(ego, ego_lane)
        curr_front_id = id(front) if front is not None else None
        if front is not None:
            try:
                lane = road.network.get_lane(ego_lane)
                ego_s = float(lane.local_coordinates(ego.position)[0])
                front_s = float(lane.local_coordinates(front.position)[0])
                curr_front_gap = front_s - ego_s
            except (ValueError, IndexError):
                curr_front_gap = float("inf")
        else:
            curr_front_gap = float("inf")

        if (prev_front_id is not None
                and curr_front_id is not None
                and curr_front_id != prev_front_id
                and curr_front_gap > (prev_front_gap or 0) + 10.0):
            overtakes += 1

        prev_front_id = curr_front_id
        prev_front_gap = curr_front_gap if curr_front_gap < float("inf") else None

        if env_info.get("crashed", False):
            crashed = True
        if terminated or truncated:
            break

    flat_env.close()

    total = max(len(speeds), 1)
    result.steps = total
    result.crashed = crashed
    result.avg_speed = float(np.mean(speeds))
    result.blocked_ratio = blocked_steps / total
    result.lc_count = lc_count
    result.overtakes = overtakes
    result.min_ttc = min_ttc
    result.expert_dist = hybrid.expert_distribution
    result.actions = actions
    return result


def _find_model() -> str:
    return str(find_model("our_method", 42))


def print_table(results: List[EvalResult]):
    """Print aggregated results table."""
    by_param = defaultdict(list)
    for r in results:
        by_param[r.param_name].append(r)

    print()
    print("=" * 130)
    print("MoE Hyperparameter Sweep Results")
    print("=" * 130)
    header = (f"{'Param':<20s} {'Crashes':>8s} {'Speed':>7s} "
              f"{'Block%':>7s} {'LC':>5s} {'Ovtakes':>8s} "
              f"{'MinTTC':>7s} {'Stack%':>7s} {'PPO%':>7s} {'RSS%':>7s}")
    print(header)
    print("-" * 130)

    baseline_name = "ttc_3.0"

    for pname in sorted(by_param.keys()):
        runs = by_param[pname]
        n = len(runs)
        crashes = sum(1 for r in runs if r.crashed)
        avg_speed = np.mean([r.avg_speed for r in runs])
        blocked_ratio = np.mean([r.blocked_ratio for r in runs])
        lc = np.mean([r.lc_count for r in runs])
        overtakes = np.mean([r.overtakes for r in runs])
        ttc_vals = [r.min_ttc for r in runs if np.isfinite(r.min_ttc)]
        avg_ttc = np.mean(ttc_vals) if ttc_vals else float("inf")
        stack_use = np.mean([r.expert_dist.get("stackelberg", 0) for r in runs])
        ppo_use = np.mean([r.expert_dist.get("ppo_rss", 0) for r in runs])
        rss_use = np.mean([r.expert_dist.get("rss_emergency", 0) for r in runs])

        marker = " <-- baseline" if pname == baseline_name else ""
        ttc_str = f"{avg_ttc:.1f}s" if np.isfinite(avg_ttc) else "inf"
        print(f"{pname:<20s} {crashes}/{n} ({crashes/n:.0%}){'':>2s} "
              f"{avg_speed:6.1f} m/s {blocked_ratio:6.1%} {lc:5.1f} {overtakes:6.1f}  "
              f"{ttc_str:>7s} {stack_use:5.1%}  {ppo_use:5.1%}  {rss_use:5.1%}"
              f"{marker}")

    print("-" * 130)

    # Per-density breakdown
    print(f"\nPer-Density Breakdown (key params)")
    print("=" * 100)
    key_params = [baseline_name, "aggro", "balanced", "ttc_2.5", "hyst_12"]

    for pname in key_params:
        if pname not in by_param:
            continue
        runs = by_param[pname]
        by_density = defaultdict(list)
        for r in runs:
            by_density[r.density].append(r)

        print(f"\n  [{pname}]")
        print(f"  {'Density':<10s} {'Speed':>7s} {'Block%':>7s} {'LC':>5s} "
              f"{'Ovtakes':>8s} {'MinTTC':>7s} {'Stack%':>7s}")
        for d in DENSITIES:
            dr = by_density.get(d, [])
            if not dr:
                continue
            spd = np.mean([r.avg_speed for r in dr])
            blk = np.mean([r.blocked_ratio for r in dr])
            lc = np.mean([r.lc_count for r in dr])
            ovt = np.mean([r.overtakes for r in dr])
            ttc = np.mean([r.min_ttc for r in dr if np.isfinite(r.min_ttc)])
            stk = np.mean([r.expert_dist.get("stackelberg", 0) for r in dr])
            print(f"  {d:<10s} {spd:6.1f} m/s {blk:6.1%} {lc:5.1f} {ovt:8.1f} "
                  f"{ttc:6.1f}s {stk:6.1%}")
    print()


def main():
    parser = argparse.ArgumentParser(description="MoE Hyperparameter Sweep")
    parser.add_argument("--quick", action="store_true",
                        help="Run quick subset only")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to PPO model .zip")
    parser.add_argument("--seeds", type=int, default=3,
                        help="Number of seeds (max 5)")
    parser.add_argument("--json-output", type=str,
                        default="results/data/moe_param_sweep.json",
                        help="Output JSON path")
    args = parser.parse_args()

    model_path = args.model or _find_model()
    grid = QUICK_GRID if args.quick else PARAM_GRID
    seeds = SEEDS[:args.seeds]

    total_runs = len(grid) * len(DENSITIES) * len(seeds)
    print(f"MoE Hyperparameter Sweep")
    print(f"  Configs: {len(grid)}")
    print(f"  Densities: {len(DENSITIES)} ({', '.join(DENSITIES)})")
    print(f"  Seeds: {len(seeds)}")
    print(f"  Total runs: {total_runs}")
    print(f"  Model: {model_path}")
    print()

    all_results: List[EvalResult] = []
    run_idx = 0
    t_start = time.time()

    for params in grid:
        pname = params["name"]
        for dkey in DENSITIES:
            for seed in seeds:
                run_idx += 1
                print(f"\r[{run_idx}/{total_runs}] {pname} | {dkey} | seed={seed} ...",
                      end="", flush=True)
                try:
                    result = evaluate_one(model_path, params, dkey, seed)
                    all_results.append(result)
                except Exception as e:
                    print(f"\n  ERROR [{pname}/{dkey}/seed={seed}]: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

    elapsed = time.time() - t_start
    print(f"\nDone in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    print_table(all_results)

    output_path = Path(args.json_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = [r.to_dict() for r in all_results]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
