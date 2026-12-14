"""Development-set 27-point static weight grid selection (F) and cross-scenario diagnostic."""
import os

for _k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[_k] = "1"

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

from environment import SpeedEfficiencyEnv, action_to_weights
from settings import CONFIG, OUT, prepare


def eval_grid_candidate(args):
    idx, u = args
    cache_path = OUT / "data" / f"dev_grid{idx:02d}_metrics.csv"
    if cache_path.exists():
        return idx, u, pd.read_csv(cache_path)
    env = SpeedEfficiencyEnv(training=False)
    w = action_to_weights(u)
    rows = []
    try:
        for sc in CONFIG["scenarios"]:
            for seed in CONFIG["development_seeds"]:
                env.reset(options=dict(scenario=sc, case_seed=seed))
                while True:
                    _, _, done, _, _ = env.advance(u, fixed_weights=w)
                    if done:
                        break
                m = env.metrics()
                m["physical_return"] = float(
                    m.get("reward_speed", 0.0)
                    + m.get("reward_time", 0.0)
                    + m.get("reward_accel", 0.0)
                    + m.get("reward_jerk", 0.0)
                    + m.get("reward_safe", 0.0)
                )
                rows.append(m)
    finally:
        env.close()
    df = pd.DataFrame(rows)
    df.to_csv(cache_path, index=False, encoding="utf-8-sig")
    return idx, u, df


def main():
    prepare()
    grid_vals = CONFIG["static_action_grid"]
    candidates = [list(u) for u in itertools.product(grid_vals, repeat=3)]
    c0_idx = candidates.index([0.0, 0.0, 0.0])

    with ProcessPoolExecutor(max_workers=9) as pool:
        results = list(pool.map(eval_grid_candidate, list(enumerate(candidates))))

    all_dfs = {idx: df for idx, _, df in results}
    c0_comp = float(all_dfs[c0_idx]["completed"].mean())

    grid_summaries = []
    per_scenario_rows = []
    for idx, u in enumerate(candidates):
        df = all_dfs[idx]
        w = action_to_weights(u).tolist()
        eligible = bool(int(df["collisions"].sum()) == 0 and float(df["completed"].mean()) >= c0_comp - 1e-9)
        grid_summaries.append(
            dict(
                index=idx,
                action=json.dumps(u),
                w_v=round(w[0], 6),
                w_a=round(w[1], 6),
                w_j=round(w[2], 6),
                physical_return=float(df["physical_return"].mean()),
                mean_speed=float(df["mean_speed"].mean()),
                travel_time=float(df["travel_time"].mean()),
                e_v_rms=float(df["e_v_rms"].mean()),
                jerk_rms=float(df["jerk_rms"].mean()),
                min_gap=float(df["min_gap"].mean()),
                min_ttc=float(df["min_ttc"].mean()),
                completed=float(df["completed"].mean()),
                collisions=int(df["collisions"].sum()),
                eligible=eligible,
            )
        )
        for sc, sub in df.groupby("scenario"):
            per_scenario_rows.append(
                dict(
                    scenario=sc,
                    index=idx,
                    action=json.dumps(u),
                    w_v=round(w[0], 6),
                    w_a=round(w[1], 6),
                    w_j=round(w[2], 6),
                    physical_return=float(sub["physical_return"].mean()),
                    mean_speed=float(sub["mean_speed"].mean()),
                    travel_time=float(sub["travel_time"].mean()),
                    e_v_rms=float(sub["e_v_rms"].mean()),
                    jerk_rms=float(sub["jerk_rms"].mean()),
                    min_gap=float(sub["min_gap"].mean()),
                    min_ttc=float(sub["min_ttc"].mean()),
                )
            )

    grid_df = pd.DataFrame(grid_summaries)
    grid_df.to_csv(OUT / "tables" / "dev_static_grid.csv", index=False, encoding="utf-8-sig")
    sc_df = pd.DataFrame(per_scenario_rows)
    sc_df.to_csv(OUT / "tables" / "dev_per_scenario_grid.csv", index=False, encoding="utf-8-sig")

    elig_df = grid_df[grid_df["eligible"]].sort_values("physical_return", ascending=False)
    best_row = elig_df.iloc[0]
    c0_row = grid_df[grid_df["index"] == c0_idx].iloc[0]
    selected = dict(
        index=int(best_row["index"]),
        action=json.loads(best_row["action"]),
        weights=[float(best_row["w_v"]), float(best_row["w_a"]), float(best_row["w_j"])],
        physical_return=float(best_row["physical_return"]),
        mean_speed=float(best_row["mean_speed"]),
        travel_time=float(best_row["travel_time"]),
        e_v_rms=float(best_row["e_v_rms"]),
        jerk_rms=float(best_row["jerk_rms"]),
        min_gap=float(best_row["min_gap"]),
        min_ttc=float(best_row["min_ttc"]),
        c0_reference=dict(
            weights=[1.0, 0.15, 0.20],
            physical_return=float(c0_row["physical_return"]),
            mean_speed=float(c0_row["mean_speed"]),
            travel_time=float(c0_row["travel_time"]),
            e_v_rms=float(c0_row["e_v_rms"]),
            jerk_rms=float(c0_row["jerk_rms"]),
            min_gap=float(c0_row["min_gap"]),
            min_ttc=float(c0_row["min_ttc"]),
        ),
    )
    scenario_best = {}
    for sc in CONFIG["scenarios"]:
        sub = sc_df[sc_df["scenario"] == sc].sort_values("physical_return", ascending=False).iloc[0]
        scenario_best[sc] = dict(
            action=json.loads(sub["action"]),
            weights=[float(sub["w_v"]), float(sub["w_a"]), float(sub["w_j"])],
            physical_return=float(sub["physical_return"]),
            mean_speed=float(sub["mean_speed"]),
            e_v_rms=float(sub["e_v_rms"]),
            jerk_rms=float(sub["jerk_rms"]),
            min_gap=float(sub["min_gap"]),
            min_ttc=float(sub["min_ttc"]),
        )
    selected["per_scenario_best_on_dev"] = scenario_best
    (OUT / "config" / "fixed_baseline.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== Selected Fixed Baseline F vs C0 & Per-Scenario Best ===")
    print(json.dumps(selected, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
