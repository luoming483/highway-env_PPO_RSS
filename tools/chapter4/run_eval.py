"""Run paired held-out suites after development selection and training have closed."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from tools.chapter4.common import (DATA, OUT, SEEDS, STEPS, GRID, METHODS, SUITES, F, FROZEN, OURS,
                           grid_job, rollout, np)
from simulation.planning.multilane import measure, GAP, TTC


@lru_cache(maxsize=3)
def actor(key, out=OUT):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    model = PPO.load(out/"models"/f"ppo_{key}", device="cpu")
    if model.num_timesteps != STEPS:
        raise ValueError("Only a final PPO policy can enter evaluation")
    return lambda obs: model.predict(obs, deterministic=True)[0]


def save(suite, scenario, label, stats, trace, actions):
    regime, key = scenario
    file = f"{suite}_{regime}_{key}_{label}.npz"
    np.savez(OUT/"traces"/file, trace=trace, actions=actions)
    # Tables report dense safety margins, including every individual learner.
    check = measure(trace, subdivisions=20)
    stats.update(min_gap=check.gap, min_ttc=check.ttc, collisions=int(check.collision),
                 gap_violations=int(check.gap < GAP), ttc_violations=int(check.ttc < TTC))
    return dict(suite=suite, regime=regime, key=key, file=file, **stats)


def paired_job(job):
    suite, scenario, optimum = job
    rows = []
    for method in METHODS:
        for key in SEEDS if method in (FROZEN, OURS) else (-1,):
            policy = actor(key) if key >= 0 else GRID[optimum] if method == F else None
            result = rollout(suite, scenario, method, policy)
            row = save(suite, scenario, f"{method}_{key}", *result)
            rows.append(dict(method=method, learner=key, **row))
    return rows


def static_job(job):
    suite, scenario, index = job
    stats, trace = grid_job(job)
    for k in ("suite", "regime", "key"):
        del stats[k]
    return save(suite, scenario, f"grid_{index}", stats, trace,
                np.tile(GRID[index], ((len(trace)+1)//2, 1)))


def main():
    import pandas as pd
    config = json.loads((DATA/"training.json").read_text())
    assert config["no_checkpoint_selection"] and config["no_seed_selection"]
    assert config["seeds"] == list(SEEDS) and config["steps"] == [STEPS]*3
    (OUT/"traces").mkdir(exist_ok=True)
    jobs = [(s, case, config["static_index"]) for s, cases in SUITES.items() for case in cases]
    results = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for group in pool.map(paired_job, jobs):
            results.extend(group)
            if len(results) % 200 == 0:
                print("paired runs", len(results), flush=True)
    df = pd.DataFrame(results)
    df.to_csv(DATA/"metrics.csv", index=False)
    print(df.groupby(["suite", "method"])[["completion", "mean_speed", "jerk_rms", "reward"]].mean(), flush=True)
    print(df[["min_gap", "min_ttc"]].min(), flush=True)
    grid = []
    jobs = [(s, case, i) for s in ("nominal", "shift") for case in SUITES[s] for i in range(27)]
    with ProcessPoolExecutor(max_workers=12) as pool:
        for row in pool.map(static_job, jobs, chunksize=3):
            grid.append(row)
            if len(grid) % 600 == 0:
                print("static runs", len(grid), flush=True)
    frame = pd.DataFrame(grid)
    frame.to_csv(DATA/"grid.csv", index=False)
    print(frame[["min_gap", "min_ttc", "completion"]].min(), flush=True)


if __name__ == "__main__":
    main()
