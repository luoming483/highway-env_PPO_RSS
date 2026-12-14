"""Export full 4-vehicle spatial footprints and 120-case speed profiles for intuitive trajectory & speed figures."""
import os

for _k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[_k] = "1"

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from environment import SpeedEfficiencyEnv, action_to_weights, physics
from settings import CONFIG, OUT
from train import LoggedPPO, SquashedPolicy

_MODELS = None


def _init_worker():
    global _MODELS
    torch.set_num_threads(1)
    _MODELS = {
        s: LoggedPPO.load(
            OUT / "data" / f"policy_seed{s}.zip",
            device="cpu",
            custom_objects={"policy_class": SquashedPolicy},
        )
        for s in CONFIG["train_seeds"]
    }


def export_detailed_scene(scenario: str, case_seed: int, f_weights: list[float], out_csv: Path):
    """Record 0.2 s state of EV, CV (slow front), FV (target front), RV (target rear) for C0, F, and L."""
    models = {
        s: LoggedPPO.load(
            OUT / "data" / f"policy_seed{s}.zip",
            device="cpu",
            custom_objects={"policy_class": SquashedPolicy},
        )
        for s in CONFIG["train_seeds"]
    }
    env = SpeedEfficiencyEnv(training=False, shift=False)
    rows = []

    def record_snapshot(method_tag: str, t_val: float, a_val: float, j_val: float, gap_val: float, ttc_val: float):
        rows.append(dict(
            method=method_tag,
            t=round(float(t_val), 3),
            ev_x=float(env.ev.position[0]),
            ev_y=float(env.ev.position[1]),
            ev_heading=float(env.ev.heading),
            ev_v=float(physics.vx(env.ev)),
            ev_a=float(a_val),
            ev_j=float(j_val),
            cv_x=float(env.cv.position[0]),
            cv_y=float(env.cv.position[1]),
            cv_v=float(physics.vx(env.cv)),
            rv_x=float(env.rv.position[0]),
            rv_y=float(env.rv.position[1]),
            rv_v=float(physics.vx(env.rv)),
            fv_x=float(env.fv.position[0]),
            fv_y=float(env.fv.position[1]),
            fv_v=float(physics.vx(env.fv)),
            gap=float(gap_val),
            ttc=float(ttc_val),
        ))

    try:
        for method_tag, mode in [("C0", "C0"), ("F", "F"), ("L_0", 0), ("L_1", 1), ("L_2", 2)]:
            obs, _ = env.reset(options={"scenario": scenario, "case_seed": case_seed})
            g0, ttc0, _ = env.safety()
            record_snapshot(method_tag, 0.0, 0.0, 0.0, g0, ttc0)

            # Step 0.2 s manually by hooking into samples after each 1 s block?
            # Wait: env.step() advances 1.0 s (5 x 0.2 s); to record surrounding cars every 0.2 s,
            # we know CV and FV have constant speed (cv_x = cv_x0 + cv_v * t, fv_x = fv_x0 + fv_v * t),
            # and env.samples ALREADY stores t, s, d, v, a, j, rear_s, rear_v, rear_a, gap, ttc, heading!
            cv_x0, cv_y0, cv_v0 = float(env.cv.position[0]), float(env.cv.position[1]), float(physics.vx(env.cv))
            fv_x0, fv_y0, fv_v0 = float(env.fv.position[0]), float(env.fv.position[1]), float(physics.vx(env.fv))
            while True:
                if mode == "C0":
                    _, _, done, _, _ = env.advance([0, 0, 0], fixed_weights=CONFIG["base_weights"])
                elif mode == "F":
                    _, _, done, _, _ = env.advance([0, 0, 0], fixed_weights=f_weights)
                else:
                    u, _ = models[mode].predict(obs, deterministic=True)
                    obs, _, done, _, _ = env.step(u)
                if done:
                    break
            # Replace rows for this method using exact 0.2 s samples + t=0 initial state
            rows = [r for r in rows if r["method"] != method_tag]
            rows.append(dict(
                method=method_tag, t=0.0,
                ev_x=0.0, ev_y=1.75, ev_heading=0.0, ev_v=20.0, ev_a=0.0, ev_j=0.0,
                cv_x=cv_x0, cv_y=cv_y0, cv_v=cv_v0,
                rv_x=float(-env.params["gap"] - 4.8), rv_y=5.25, rv_v=float(env.params["rv"]),
                fv_x=fv_x0, fv_y=fv_y0, fv_v=fv_v0,
                gap=float(g0), ttc=float(ttc0),
                travel_time=float(env.travel), lc_start=float(env.start) if env.start is not None else -1.0,
            ))
            prev_a = None
            for idx_s, smp in enumerate(env.samples):
                tv = round(float(smp["t"]), 3)
                # True finite-difference jerk matching Chapter 2 evaluation (0 at first 0.2 s sample)
                true_j = 0.0 if prev_a is None else (float(smp["a"]) - prev_a) / 0.2
                prev_a = float(smp["a"])
                rows.append(dict(
                    method=method_tag,
                    t=tv,
                    ev_x=float(smp["s"]),
                    ev_y=float(smp["d"]),
                    ev_heading=float(smp["heading"]),
                    ev_v=float(smp["v"]),
                    ev_a=float(smp["a"]),
                    ev_j=float(true_j),
                    cv_x=float(cv_x0 + cv_v0 * tv),
                    cv_y=cv_y0,
                    cv_v=cv_v0,
                    rv_x=float(smp["rear_s"]),
                    rv_y=5.25,
                    rv_v=float(smp["rear_v"]),
                    fv_x=float(fv_x0 + fv_v0 * tv),
                    fv_y=fv_y0,
                    fv_v=fv_v0,
                    gap=float(smp["gap"]),
                    ttc=float(smp["ttc"]),
                    travel_time=float(env.travel),
                    lc_start=float(env.start) if env.start is not None else -1.0,
                ))
    finally:
        env.close()

    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


def _collect_speed_case(task):
    sc, cseed, f_weights = task
    env = SpeedEfficiencyEnv(training=False, shift=False)
    time_grid = np.round(np.arange(0.0, 10.21, 0.2), 2)
    out = []
    try:
        for method_name in ["C0", "F", "Afreeze", "L"]:
            if method_name in ("C0", "F"):
                env.reset(options={"scenario": sc, "case_seed": cseed})
                fw = CONFIG["base_weights"] if method_name == "C0" else f_weights
                while True:
                    _, _, done, _, _ = env.advance([0, 0, 0], fixed_weights=fw)
                    if done:
                        break
                ts = np.array([0.0] + [r["t"] for r in env.samples])
                vs = np.array([20.0] + [r["v"] for r in env.samples])
                # Hold terminal velocity after crossing 200 m finish line so ensemble curve has no survivorship bias
                v_interp = np.interp(time_grid, ts, vs, right=vs[-1])
                for tg, vg in zip(time_grid, v_interp):
                    out.append(dict(scenario=sc, case_seed=cseed, method=method_name, t=float(tg), v=float(vg)))
            else:
                v_models = []
                for s, model in _MODELS.items():
                    obs, _ = env.reset(options={"scenario": sc, "case_seed": cseed})
                    if method_name == "Afreeze":
                        u0, _ = model.predict(obs, deterministic=True)
                        w0 = action_to_weights(u0)
                        while True:
                            _, _, done, _, _ = env.advance(u0, fixed_weights=w0)
                            if done:
                                break
                    else:
                        while True:
                            ut, _ = model.predict(obs, deterministic=True)
                            obs, _, done, _, _ = env.step(ut)
                            if done:
                                break
                    ts = np.array([0.0] + [r["t"] for r in env.samples])
                    vs = np.array([20.0] + [r["v"] for r in env.samples])
                    v_models.append(np.interp(time_grid, ts, vs, right=vs[-1]))
                v_avg = np.mean(v_models, axis=0)
                for tg, vg in zip(time_grid, v_avg):
                    out.append(dict(scenario=sc, case_seed=cseed, method=method_name, t=float(tg), v=float(vg)))
    finally:
        env.close()
    return out


def select_yield_seed(eval_df: pd.DataFrame, fallback: int) -> int:
    """Use the earliest qualifying C0 start for Fig. 3.4, breaking ties by seed."""
    delayed = eval_df.loc[
        (eval_df["suite"] == "nominal") & (eval_df["scenario"] == "S4")
        & (eval_df["method"] == "C0") & (eval_df["lc_start"] >= 5.5)
    ].sort_values(["lc_start", "case_seed"])
    return fallback if delayed.empty else int(delayed.iloc[0]["case_seed"])


def main():
    fixed = json.loads((OUT / "config" / "fixed_baseline.json").read_text(encoding="utf-8"))
    f_w = fixed["weights"]

    # 1. Export detailed 4-vehicle trajectory for S2 first test seed (free/prompt merge vs C0 hesitation)
    s2_seed = CONFIG["evaluation_seeds"][0]
    export_detailed_scene("S2", s2_seed, f_w, OUT / "data" / "detailed_scene_S2.csv")

    # 2. Export detailed 4-vehicle trajectory for S4 representative interactive yield-then-merge case
    # Pick the first evaluation seed in S4 where ego waits for fast rear car (lc_start > 0) so interaction is visible!
    eval_df = pd.read_csv(OUT / "data" / "evaluation_paired_cases.csv")
    s4_sub = eval_df[(eval_df["suite"] == "nominal") & (eval_df["scenario"] == "S4") & (eval_df["method"] == "L")].sort_values("case_seed")
    s4_wait = s4_sub[s4_sub["lc_start"] > 0.5]
    s4_seed = int(s4_wait.iloc[0]["case_seed"]) if len(s4_wait) else CONFIG["evaluation_seeds"][0]
    export_detailed_scene("S4", s4_seed, f_w, OUT / "data" / "detailed_scene_S4.csv")
    s4_yield_seed = select_yield_seed(eval_df, s4_seed)
    export_detailed_scene("S4", s4_yield_seed, f_w, OUT / "data" / "detailed_scene_S4_yield.csv")
    print(f"Exported detailed scenes: S2 (case {s2_seed}), S4 (case {s4_seed}), S4 yield (case {s4_yield_seed})", flush=True)

    # 3. Collect all 120 nominal test episodes' 0.2 s speed profiles across S1-S4
    tasks = [(sc, cseed, f_w) for sc in ["S1", "S2", "S3", "S4"] for cseed in CONFIG["evaluation_seeds"]]
    all_speed_rows = []
    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as pool:
        for part in pool.map(_collect_speed_case, tasks):
            all_speed_rows.extend(part)
    pd.DataFrame(all_speed_rows).to_csv(OUT / "data" / "nominal_120_speed_profiles.csv", index=False, encoding="utf-8-sig")
    print("Exported nominal_120_speed_profiles.csv:", len(all_speed_rows), "rows", flush=True)


if __name__ == "__main__":
    main()
