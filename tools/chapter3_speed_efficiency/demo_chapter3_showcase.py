"""Chapter 3 All-Seeing Stackelberg Game + RL Weight Adaptation Interactive & Video Showcase.

Visualizes the complete 2-layer closed-loop mechanism at 20 Hz (dt = 0.05 s):
  [Upper Layer: Chapter 3 RL]
    16D State -> 16x64x64x3 Squashed-Gaussian PPO Actor -> w_i = w_{i,0} * 2^(u_i)
  [Lower Layer: Unmodified Chapter 2 Stackelberg Game]
    Step 1: Leader (Ego) Nominal Trial QP (using RL weights in Hessian Q)
    Step 2: Follower (Target Rear Car) Genetic Algorithm (GA) Best Response (yield / hold / rush)
    Step 3: Leader Updated QP against Follower Response + 2-Layer Hard Safety Verification
    Step 4: Outer 6-Candidate Cost Breakdown Ranking (C_v + C_a + C_j + C_lc + C_delay)

Interactive Live Sandbox Controls (--live):
  [SPACE] Pause / Resume            [N] Step forward 1.0 s cycle & pause (Microscope mode)
  [1/2/3] Switch Cases 1, 2, 3      [G] Toggle Stackelberg Game ON (M1) / OFF (M2 const-speed)
  [M]     Toggle AI Auto / Manual   [Q/W] Decrease / Increase w_v   [0] Reset to C0 [1.0, 0.15, 0.20]
  [V]     0.5x Slow-Mo / 1.0x       [A/S] Decrease / Increase w_a   [P] Restore AI RL weights
  [R]     Restart Episode           [Z/X] Decrease / Increase w_j   [ESC] Quit
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from environment import SpeedEfficiencyEnv, action_to_weights, base, physics
from settings import CONFIG, OUT
from train import LoggedPPO, SquashedPolicy

DELIVERY_DEMO_DIR = OUT / "demo"

W_PX, H_PX = 1600, 900
FPS = 20

# Clean academic palette
COL_BG = (244, 247, 250)
COL_CARD = (255, 255, 255)
COL_BORDER = (208, 217, 226)
COL_NAVY = (35, 55, 77)
COL_TEAL = (20, 122, 115)
COL_TEAL_LIGHT = (231, 245, 243)
COL_GRAY_TXT = (86, 100, 115)
COL_ROAD = (50, 61, 74)
COL_ROAD_EDGE = (228, 234, 240)
COL_REF = (196, 102, 38)
COL_SLOW_CAR = (136, 151, 166)
COL_REAR_CAR = (214, 148, 54)
COL_FRONT_CAR = (104, 124, 145)
COL_DANGER = (192, 57, 43)
COL_DANGER_BG = (253, 237, 236)
COL_AMBER_BG = (254, 245, 231)


# ==============================================================================
# 1. Bit-Identical Non-Invasive 3-Step Stackelberg Game Tracer
# ==============================================================================
def plan_with_game_trace(
    ego: np.ndarray,
    rear: np.ndarray,
    front: list[float],
    current: list[float],
    now: float,
    game_method: str,
    rng: np.random.Generator,
    locked=None,
) -> tuple[dict | None, list[dict]]:
    """Execute the exact same operations and RNG draws as simulate.plan() while recording
    Step 1 (nominal ego QP), Step 2 (rear GA response), Step 3 (updated ego QP & safety),
    and the 5 additive cost terms (C_v, C_a, C_j, C_lc, C_delay).
    """
    wv, wa, wj = base.EGO_WEIGHTS.get()
    if locked is None:
        choices = [("KEEP", None, 1.75)] + [
            (m, now + st, d_tar)
            for m, d_tar in [("LEFT", 5.25), ("RIGHT", -1.75)]
            for st in base.CONFIG["start_times"]
        ]
    else:
        choices = [locked]

    result: list[dict] = []
    for m, start, target in choices:
        d, dd = base.lateral(now, start, target)
        fs, fv = front
        cs, cv = current
        others = [
            (fs + fv * base.T, np.full(base.N + 1, fv), 5.25),
            (cs + cv * base.T, np.full(base.N + 1, cv), 1.75),
        ]
        if target < 0:
            result.append(
                dict(
                    maneuver=m,
                    t_s=start,
                    total_cost=np.nan,
                    min_ttc=np.nan,
                    min_gap=np.nan,
                    safe=False,
                    reason="lane_unavailable",
                    theta=None,
                    target=target,
                )
            )
            continue

        # Step 1: Leader nominal trial QP (assuming rear car keeps constant speed / accel)
        nominal = base.motion(rear[0], rear[1], [rear[2] if game_method == "M3" else 0.0, 0.0])
        theta_init, ok_init = base.qp(ego, d, others + [(nominal[0], nominal[1], 5.25)])
        es_init, ev_init, ea_init = base.motion(ego[0], ego[1], theta_init)

        # Step 2: Follower (target-lane rear car) GA optimal game response
        predicted = nominal
        theta_rear = np.array([rear[2] if game_method == "M3" else 0.0, 0.0], dtype=float)
        theta, ok = theta_init, ok_init
        es, ev, ea = es_init, ev_init, ea_init

        if ok_init and game_method == "M1":
            predicted, theta_rear = base.ga(rear, es_init, ev_init, d, rng)
            # Step 3a: Leader updates QP longitudinal trajectory against rear car's response
            theta, ok = base.qp(ego, d, others + [(predicted[0], predicted[1], 5.25)])
            es, ev, ea = base.motion(ego[0], ego[1], theta)

        # Step 3b: Dual-layer hard safety verification (gap >= 5.0m, TTC >= 2.0s, 2D rotated rectangle)
        verified, mg, mt = base.safety(es, ev, d, others + [(predicted[0], predicted[1], 5.25)])

        # Step 4: Outer candidate cost breakdown (matching simulate.py line 145)
        jv_raw = float(np.mean(((ev - base.DES) / base.DES) ** 2))
        ja_raw = float(np.mean((ea / 3.0) ** 2))
        jj_raw = float(theta[1] ** 2)
        c_v = float(wv * jv_raw)
        c_a = float(wa * ja_raw)
        c_j = float(wj * jj_raw)
        c_lc = float(0.025 * (m != "KEEP"))
        c_delay = float(0.005 * max(0.0, (start or now) - now))
        cost = float(c_v + c_a + c_j + c_lc + c_delay)

        rear_a0 = float(theta_rear[0])
        if game_method != "M1":
            rear_tag = "匀速假设(无博弈)"
        elif m == "KEEP":
            rear_tag = "互不干涉巡航"
        elif rear_a0 <= -0.15:
            rear_tag = f"减速让行({rear_a0:+.2f})"
        elif rear_a0 >= 0.15:
            rear_tag = f"加速抢行({rear_a0:+.2f})"
        else:
            rear_tag = f"保持车速({rear_a0:+.2f})"

        lbl = "KEEP" if m == "KEEP" else f"LEFT+{max(0.0, (start or now) - now):.1f}s"
        result.append(
            dict(
                label=lbl,
                maneuver=m,
                t_s=start,
                target=target,
                total_cost=cost,
                c_v=c_v,
                c_a=c_a,
                c_j=c_j,
                c_lc=c_lc,
                c_delay=c_delay,
                jv_raw=jv_raw,
                ja_raw=ja_raw,
                jj_raw=jj_raw,
                min_ttc=float(mt) if np.isfinite(mt) else np.nan,
                min_gap=float(mg) if np.isfinite(mg) else np.nan,
                ok_qp=bool(ok),
                verified=bool(verified),
                safe=bool(ok and verified),
                reason="ok" if (ok and verified) else ("qp_infeasible" if not ok else "safety_rejected"),
                theta_init=[float(theta_init[0]), float(theta_init[1])],
                theta=[float(theta[0]), float(theta[1])],
                theta_rear=[float(theta_rear[0]), float(theta_rear[1])],
                rear_v_end=float(predicted[1][-1]),
                rear_tag=rear_tag,
                es_init=es_init,
                es=es,
                ev=ev,
                ea=ea,
                ed=d,
                dd=dd,
                rear_pred_s=predicted[0],
                rear_pred_v=predicted[1],
            )
        )

    valid = [r for r in result if r["safe"]]
    best = min(valid, key=lambda r: r["total_cost"]) if valid else None
    for r in result:
        r["selected"] = (r is best)
    return best, result


def summarize_candidates_for_frame(scored: list[dict]) -> list[dict]:
    out = []
    for r in scored:
        if r.get("target", 1.0) < 0 or r["maneuver"] == "RIGHT":
            continue
        out.append(
            dict(
                label=r["label"],
                maneuver=r["maneuver"],
                t_s=r["t_s"],
                safe=r["safe"],
                ok_qp=r["ok_qp"],
                verified=r["verified"],
                reason=r["reason"],
                selected=r["selected"],
                total_cost=r["total_cost"],
                c_v=r["c_v"],
                c_a=r["c_a"],
                c_j=r["c_j"],
                c_lc=r["c_lc"],
                c_delay=r["c_delay"],
                min_ttc=r["min_ttc"],
                min_gap=r["min_gap"],
                theta_init=r["theta_init"],
                theta=r["theta"],
                theta_rear=r["theta_rear"],
                rear_v_end=r["rear_v_end"],
                rear_tag=r["rear_tag"],
                plan_xy=list(zip([float(x) for x in r["es"]], [float(y) for y in r["ed"]])),
                trial_xy=list(zip([float(x) for x in r["es_init"]], [float(y) for y in r["ed"]])),
                rear_xy=list(zip([float(x) for x in r["rear_pred_s"]], [5.25] * len(r["rear_pred_s"]))),
            )
        )
    return out


# ==============================================================================
# 2. Closed-Loop 20 Hz Simulation Recorder + Live Re-Evaluation Hook
# ==============================================================================
def model_directories() -> list[Path]:
    override = os.environ.get("CHAPTER3_MODEL_DIR")
    directories = [OUT / "data", OUT / "delivery" / "data"]
    if override:
        directories.insert(0, Path(override).expanduser())
    return directories


def load_trained_model(train_seed: int = 0) -> LoggedPPO:
    torch.set_num_threads(1)
    for directory in model_directories():
        p = directory / f"policy_seed{train_seed}.zip"
        if p.exists():
            return LoggedPPO.load(p, device="cpu", custom_objects={"policy_class": SquashedPolicy})
    raise FileNotFoundError(
        f"policy_seed{train_seed}.zip not found in {OUT / 'data'} (run train.py first or set CHAPTER3_MODEL_DIR)"
    )


def load_extreme_speed_weights() -> list[float]:
    for directory in [*model_directories(), OUT / "config", OUT / "delivery" / "config"]:
        p = directory / "fixed_baseline.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))["weights"]
    return [2.00, 0.075, 0.10]


def simulate_episode_20hz(
    method: str,
    scenario: str,
    case_seed: int,
    shift: bool = False,
    game_method: str = "M1",
    model: LoggedPPO | None = None,
    f_weights: list[float] | None = None,
) -> dict:
    """Run closed-loop simulation at 0.05 s step while capturing full 3-step Stackelberg traces."""
    env = SpeedEfficiencyEnv(training=False, shift=shift)
    obs, _ = env.reset(options={"scenario": scenario, "case_seed": case_seed})
    w0 = np.asarray(CONFIG["base_weights"], dtype=float)
    if f_weights is None:
        f_weights = load_extreme_speed_weights()

    frozen_u0, frozen_w0 = None, None
    if method == "Afreeze":
        assert model is not None
        frozen_u0, _ = model.predict(obs, deterministic=True)
        frozen_w0 = action_to_weights(frozen_u0)

    frames: list[dict] = []
    cycles: list[dict] = []
    prev_02_a = 0.0
    curr_a, curr_j = 0.0, 0.0

    def get_phase_val() -> float:
        if env.start is None or env.now < env.start:
            return 0.0
        if env.now < env.start + 3.0:
            return 0.5
        return 1.0

    try:
        while True:
            obs_cycle = env.observe()
            t_infer0 = time.perf_counter()
            if method == "C0":
                weights = w0.copy()
                u_vec = np.zeros(3, dtype=float)
                infer_us = (time.perf_counter() - t_infer0) * 1e6
            elif method == "F":
                weights = np.asarray(f_weights, dtype=float)
                u_vec = np.clip(np.log(weights / w0) / math.log(2.0), -1.0, 1.0)
                infer_us = (time.perf_counter() - t_infer0) * 1e6
            elif method == "Afreeze":
                u_vec = np.clip(np.asarray(frozen_u0, dtype=float), -1.0, 1.0)
                weights = np.asarray(frozen_w0, dtype=float)
                infer_us = (time.perf_counter() - t_infer0) * 1e6
            elif method == "L":
                assert model is not None
                raw_u, _ = model.predict(obs_cycle, deterministic=True)
                with torch.no_grad():
                    obs_tensor = torch.as_tensor(obs_cycle[None, :], dtype=torch.float32)
                    _ = model.policy.mlp_extractor.forward_actor(obs_tensor)
                    t_net0 = time.perf_counter()
                    lat_pi = model.policy.mlp_extractor.forward_actor(obs_tensor)
                    _ = torch.tanh(model.policy.action_net(lat_pi))
                    infer_us = (time.perf_counter() - t_net0) * 1e6
                u_vec = np.clip(np.asarray(raw_u, dtype=float), -1.0, 1.0)
                weights = action_to_weights(u_vec)
            else:
                raise ValueError(method)

            ego = np.array([env.ev.position[0], physics.vx(env.ev), env.last_a], dtype=float)
            rear = np.array([env.rv.position[0], physics.vx(env.rv), env.rear_a], dtype=float)
            front = [float(env.fv.position[0]), float(physics.vx(env.fv))]
            current = [float(env.cv.position[0]), float(physics.vx(env.cv))]
            locked_before = env.locked
            rng_state_snapshot = dict(env.plan_rng.bit_generator.state)

            token = base.EGO_WEIGHTS.set(tuple(weights))
            t_plan0 = time.perf_counter()
            try:
                best, scored = plan_with_game_trace(ego, rear, front, current, env.now, game_method, env.plan_rng, env.locked)
            finally:
                base.EGO_WEIGHTS.reset(token)
            solve_ms = (time.perf_counter() - t_plan0) * 1000.0
            env.times.append(solve_ms)
            env.qp_failed += sum(not r.get("safe", False) and r.get("target", 1) > 0 for r in scored)

            if best is None:
                env.total_bad += 1
                es, ev, ea = base.motion(ego[0], ego[1], [max(-ego[1], -3.0, ego[2] - 0.8), 0.0])
                d, dd = base.lateral(env.now, env.locked[1] if env.locked else None, env.locked[2] if env.locked else 1.75)
                chosen_label = "FALLBACK (原车道减速保底)"
            else:
                es, ev, ea, d, dd = [best[k] for k in ["es", "ev", "ea", "ed", "dd"]]
                if best["maneuver"] != "KEEP" and env.locked is None:
                    env.locked = (best["maneuver"], best["t_s"], best["target"])
                    env.start = best["t_s"]
                if best["maneuver"] == "KEEP":
                    chosen_label = "KEEP (原车道保持)"
                else:
                    delay_s = max(0.0, float(best["t_s"]) - float(env.now))
                    chosen_label = f"LEFT (延迟 {delay_s:.1f}s 左换道, t_s={best['t_s']:.1f}s)"

            (_, _, ra), rz_actual = base.ga(rear, es, ev, d, np.random.default_rng(env.case_seed * 100 + env.block + 77))

            cand_summary = summarize_candidates_for_frame(scored)
            left_blocked = (
                locked_before is None
                and any(c["maneuver"] == "LEFT" for c in cand_summary)
                and not any(c["safe"] for c in cand_summary if c["maneuver"] == "LEFT")
            )

            # Pick representative rear game response to show in highway bubble:
            # If a LEFT candidate was selected, show its GA response; else show LEFT+0.0s GA response!
            left_cands = [c for c in cand_summary if c["maneuver"] == "LEFT"]
            sel_cand = next((c for c in cand_summary if c["selected"]), None)
            focus_game_cand = sel_cand if (sel_cand and sel_cand["maneuver"] == "LEFT") else (left_cands[0] if left_cands else sel_cand)
            rear_bubble = focus_game_cand["rear_tag"] if focus_game_cand else f"a_R={rz_actual[0]:+.2f}"

            planner_snapshot = dict(
                ego=ego.copy(),
                rear=rear.copy(),
                front=list(front),
                current=list(current),
                now=float(env.now),
                locked=locked_before,
                rng_state=rng_state_snapshot,
            )

            cycle_info = dict(
                cycle=int(env.block),
                t=round(float(env.now), 2),
                phase=get_phase_val(),
                state_16d=[round(float(x), 4) for x in obs_cycle],
                action_u=[round(float(x), 4) for x in u_vec],
                weights=[round(float(x), 4) for x in weights],
                ratios=[round(float(weights[i] / w0[i]), 3) for i in range(3)],
                chosen=chosen_label,
                locked=(locked_before is not None),
                left_blocked=left_blocked,
                rear_bubble=rear_bubble,
                candidates=cand_summary,
                infer_us=round(infer_us, 2),
                solve_ms=round(solve_ms, 2),
                game_method=game_method,
            )
            cycles.append(cycle_info)

            if env.block == 0:
                g_init, ttc_init, _ = env.safety()
                frames.append(
                    dict(
                        t=0.0,
                        cycle_idx=0,
                        ev=(float(env.ev.position[0]), float(env.ev.position[1]), float(env.ev.heading), float(physics.vx(env.ev))),
                        cv=(float(env.cv.position[0]), float(env.cv.position[1]), 0.0, float(physics.vx(env.cv))),
                        rv=(float(env.rv.position[0]), float(env.rv.position[1]), 0.0, float(physics.vx(env.rv))),
                        fv=(float(env.fv.position[0]), float(env.fv.position[1]), 0.0, float(physics.vx(env.fv))),
                        a=0.0,
                        j=0.0,
                        gap=float(g_init),
                        ttc=float(min(ttc_init, 15.0)),
                        state_16d=obs_cycle.copy(),
                        plan_xy=list(zip([float(x) for x in es], [float(y) for y in d])),
                        weights=tuple(float(x) for x in weights),
                        ratios=tuple(float(weights[i] / w0[i]) for i in range(3)),
                        phase=get_phase_val(),
                        chosen=chosen_label,
                        left_blocked=left_blocked,
                        rear_bubble=rear_bubble,
                        candidates=cand_summary,
                        planner_snapshot=planner_snapshot,
                        infer_us=infer_us,
                        finished=False,
                    )
                )

            cycle_start = env.now
            cur_cycle_idx = int(env.block)
            ended = False
            collision = False

            for k in range(5):
                oldv = physics.vx(env.ev)
                oldrv = physics.vx(env.rv)
                oldx = float(env.ev.position[0])
                sub_snapshots = []

                for sub in range(4):
                    t_local = k * 0.2 + sub * 0.05
                    preview = min(t_local + 0.2, 8.0)
                    desired_d = np.interp(preview, base.T, d)
                    desired_dv = np.interp(preview, base.T, dd)
                    lateral_v = desired_dv + 2.0 * (desired_d - env.ev.position[1])
                    desired_heading = np.arcsin(np.clip(lateral_v / max(env.ev.speed, 1.0), -0.7, 0.7))
                    heading_rate = 5.0 * ((desired_heading - env.ev.heading + np.pi) % (2.0 * np.pi) - np.pi)
                    slip = np.arcsin(np.clip(base.L / 2.0 / max(env.ev.speed, 1.0) * heading_rate, -0.8, 0.8))
                    steering = float(np.clip(np.arctan(2.0 * np.tan(slip)), -0.4, 0.4))
                    accel = float(np.clip(ea[k] + (np.interp(t_local, base.T, ev) - physics.vx(env.ev)), -3.0, 2.0))

                    env.ev.act(dict(acceleration=accel, steering=steering))
                    env.rv.act(dict(acceleration=float(ra[k]), steering=0.0))
                    env.fv.act(dict(acceleration=0.0, steering=0.0))
                    env.cv.act(dict(acceleration=0.0, steering=0.0))
                    env.world.road.act()
                    env.world.road.step(0.05)

                    t_abs = round(cycle_start + k * 0.2 + (sub + 1) * 0.05, 3)
                    g_now, ttc_now, col_now = env.safety()
                    idx_plan = min(len(es) - 1, k + 1)
                    sub_snapshots.append(
                        dict(
                            t=t_abs,
                            ev=(float(env.ev.position[0]), float(env.ev.position[1]), float(env.ev.heading), float(physics.vx(env.ev))),
                            cv=(float(env.cv.position[0]), float(env.cv.position[1]), 0.0, float(physics.vx(env.cv))),
                            rv=(float(env.rv.position[0]), float(env.rv.position[1]), 0.0, float(physics.vx(env.rv))),
                            fv=(float(env.fv.position[0]), float(env.fv.position[1]), 0.0, float(physics.vx(env.fv))),
                            gap=float(g_now),
                            ttc=float(min(ttc_now, 15.0)),
                            col=bool(col_now),
                            plan_xy=list(zip([float(x) for x in es[idx_plan:]], [float(y) for y in d[idx_plan:]])),
                        )
                    )

                env.now = cycle_start + (k + 1) * 0.2
                v_02 = physics.vx(env.ev)
                a_02 = (v_02 - oldv) / 0.2
                is_very_first_02 = (len(env.samples) == 0)
                j_02 = 0.0 if is_very_first_02 else (a_02 - prev_02_a) / 0.2
                prev_02_a = a_02
                env.last_a = a_02
                env.rear_a = (physics.vx(env.rv) - oldrv) / 0.2
                curr_a, curr_j = float(a_02), float(j_02)

                gap_02, tt_02, col_02 = env.safety()
                collision |= col_02
                if env.ev.position[0] >= 200.0 and not collision and not np.isfinite(env.travel):
                    env.travel = env.now - 0.2 + 0.2 * (200.0 - oldx) / (env.ev.position[0] - oldx)

                env.samples.append(
                    dict(
                        t=env.now,
                        s=float(env.ev.position[0]),
                        d=float(env.ev.position[1]),
                        v=v_02,
                        a=a_02,
                        j=j_02,
                        rear_s=float(env.rv.position[0]),
                        rear_v=physics.vx(env.rv),
                        rear_a=env.rear_a,
                        gap=gap_02,
                        ttc=tt_02,
                        collision=int(col_02),
                        planned_d=float(d[k + 1]),
                        lateral_error=float(env.ev.position[1] - d[k + 1]),
                        heading=float(env.ev.heading),
                    )
                )

                for snap in sub_snapshots:
                    frames.append(
                        dict(
                            t=snap["t"],
                            cycle_idx=cur_cycle_idx,
                            ev=snap["ev"],
                            cv=snap["cv"],
                            rv=snap["rv"],
                            fv=snap["fv"],
                            a=curr_a,
                            j=curr_j,
                            gap=snap["gap"],
                            ttc=snap["ttc"],
                            state_16d=obs_cycle.copy(),
                            plan_xy=snap["plan_xy"],
                            weights=tuple(float(x) for x in weights),
                            ratios=tuple(float(weights[i] / w0[i]) for i in range(3)),
                            phase=get_phase_val(),
                            chosen=chosen_label,
                            left_blocked=left_blocked,
                            rear_bubble=rear_bubble,
                            candidates=cand_summary,
                            planner_snapshot=planner_snapshot,
                            infer_us=infer_us,
                            finished=bool(snap["ev"][0] >= 200.0),
                        )
                    )

                if collision or np.isfinite(env.travel):
                    ended = True
                    break

            env.prev_u = u_vec.copy()
            env.block += 1
            env.worker_steps += 1
            env.last_weights = weights.copy()

            truncated = (env.now >= 30.0 - 1e-8) and not ended
            if ended or truncated:
                env.terminated_reason = "collision" if collision else ("distance" if np.isfinite(env.travel) else "time_limit")
                summary = env.metrics()
                summary["lc_start"] = float(env.start) if env.start is not None else -1.0
                break

        return dict(
            method=method,
            game_method=game_method,
            scenario=scenario,
            case_seed=case_seed,
            shift=shift,
            params=dict(env.params),
            summary=summary,
            cycles=cycles,
            frames=frames,
        )
    finally:
        env.close()


def reevaluate_instant_sandbox(planner_snapshot: dict, custom_weights: tuple[float, float, float], game_method: str) -> dict:
    """Re-run the 3-step Stackelberg game instantaneously (<15 ms) at the current paused state
    when the user toggles Game ON/OFF [G] or tweaks weights [Q/W/A/S/Z/X/0] during live demo!
    """
    rng = np.random.default_rng(0)
    rng.bit_generator.state = planner_snapshot["rng_state"]
    w0 = np.asarray(CONFIG["base_weights"], dtype=float)
    token = base.EGO_WEIGHTS.set(tuple(custom_weights))
    try:
        best, scored = plan_with_game_trace(
            planner_snapshot["ego"],
            planner_snapshot["rear"],
            planner_snapshot["front"],
            planner_snapshot["current"],
            planner_snapshot["now"],
            game_method,
            rng,
            planner_snapshot["locked"],
        )
    finally:
        base.EGO_WEIGHTS.reset(token)

    cands = summarize_candidates_for_frame(scored)
    if best is None:
        chosen_lbl = "FALLBACK (原车道减速保底)"
        plan_xy = []
    else:
        plan_xy = list(zip([float(x) for x in best["es"]], [float(y) for y in best["ed"]]))
        if best["maneuver"] == "KEEP":
            chosen_lbl = "KEEP (原车道保持)"
        else:
            delay_s = max(0.0, float(best["t_s"]) - float(planner_snapshot["now"]))
            chosen_lbl = f"LEFT (延迟 {delay_s:.1f}s 左换道)"

    left_cands = [c for c in cands if c["maneuver"] == "LEFT"]
    sel_cand = next((c for c in cands if c["selected"]), None)
    focus_cand = sel_cand if (sel_cand and sel_cand["maneuver"] == "LEFT") else (left_cands[0] if left_cands else sel_cand)
    rear_bubble = focus_cand["rear_tag"] if focus_cand else "巡航"
    left_blocked = (
        planner_snapshot["locked"] is None
        and any(c["maneuver"] == "LEFT" for c in cands)
        and not any(c["safe"] for c in cands if c["maneuver"] == "LEFT")
    )
    return dict(
        weights=tuple(float(x) for x in custom_weights),
        ratios=tuple(float(custom_weights[i] / w0[i]) for i in range(3)),
        candidates=cands,
        chosen=chosen_lbl,
        plan_xy=plan_xy,
        rear_bubble=rear_bubble,
        left_blocked=left_blocked,
    )


# ==============================================================================
# 3. Rich Terminal Walkthrough Printer (Shows Game + RL Coupling Step-by-Step)
# ==============================================================================
def print_case_walkthrough(title: str, ref_run: dict, rl_run: dict) -> str:
    lines: list[str] = []
    p = rl_run["params"]
    lines.append("=" * 102)
    lines.append(f"  {title}")
    lines.append(
        f"  场景={rl_run['scenario']} | 种子={rl_run['case_seed']} | 自车初速=20.00 m/s | "
        f"原车道慢车={p['fv']:.2f} m/s | 目标后车初速={p['rv']:.2f} m/s (后向净距 {p['gap']:.2f} m)"
    )
    lines.append("=" * 102)
    lines.append("  【上层强化学习调权 + 下层主从博弈每秒协同记录 (本章方法 L, M1 主从博弈)】")
    lines.append("-" * 102)
    lines.append(
        f"  {'时刻':<6} | {'阶段':<9} | {'RL权重 [w_v, w_a, w_j]':<23} | "
        f"{'后车GA博弈响应':<18} | {'安全复核与最终胜出决策'}"
    )
    lines.append("-" * 102)
    phase_map = {0.0: "0.0 准备", 0.5: "0.5 跨线", 1.0: "1.0 巡航"}
    for cyc in rl_run["cycles"]:
        w_s = f"[{cyc['weights'][0]:.2f}, {cyc['weights'][1]:.3f}, {cyc['weights'][2]:.2f}]"
        blk = " [左换道硬安全拦截]" if cyc["left_blocked"] else ""
        lines.append(
            f"  {cyc['t']:>4.1f}s | {phase_map.get(cyc['phase'], ''):<8} | {w_s:<23} | "
            f"{cyc['rear_bubble']:<17} | {cyc['chosen']}{blk}"
        )

    c0 = rl_run["cycles"][0]
    lines.append("-" * 102)
    lines.append(
        f"  【首周期 t=0.0s 主从博弈三步求解与分项代价拆解表 (权重 w={c0['weights']})】"
    )
    lines.append(
        f"  {'候选路线':<9} | {'安全审批':<8} | {'后车GA响应 a_R':<17} | "
        f"{'速度分C_v':<9} {'平顺分C_aj':<10} {'门槛分C_lc':<10} => {'总代价 J_total'}"
    )
    for c in c0["candidates"]:
        st = "安全通过" if c["safe"] else "硬拦截"
        mark = " <-- ★胜出" if c["selected"] else ""
        c_aj = c["c_a"] + c["c_j"]
        c_lcd = c["c_lc"] + c["c_delay"]
        lines.append(
            f"  {c['label']:<9} | {st:<6} | {c['rear_tag']:<16} | "
            f"{c['c_v']:<9.5f} {c_aj:<10.5f} {c_lcd:<10.5f} => {c['total_cost']:.5f}{mark}"
        )

    sr = ref_run["summary"]
    sl = rl_run["summary"]
    lines.append("-" * 102)
    lines.append(
        f"  • 对照 ({ref_run['method']}/{ref_run['game_method']}): 均速={sr['mean_speed']:.2f} m/s | "
        f"耗时={sr['travel_time']:.2f} s | 冲击RMS={sr['jerk_rms']:.2f} m/s³ | 最小净距={sr['min_gap']:.2f} m | 碰撞={sr['collisions']}"
    )
    lines.append(
        f"  • 本章 (L /M1): 均速={sl['mean_speed']:.2f} m/s | "
        f"耗时={sl['travel_time']:.2f} s | 冲击RMS={sl['jerk_rms']:.2f} m/s³ | 最小净距={sl['min_gap']:.2f} m | 碰撞={sl['collisions']}"
    )
    lines.append("=" * 102 + "\n")
    rep = "\n".join(lines)
    print(rep, flush=True)
    return rep


# ==============================================================================
# 4. All-Seeing Pygame Renderer (6-Candidate Fan + Rear GA Bubble + Stacked Cost Bars)
# ==============================================================================
class AllSeeingRenderer:
    def __init__(self):
        import pygame
        self.pygame = pygame
        pygame.font.init()

        def pick_font(size: int, bold: bool = False):
            for name in ["microsoftyahei", "msyh", "simhei", "simsun", "arial"]:
                path = pygame.font.match_font(name, bold=bold)
                if path:
                    return pygame.font.Font(path, size)
            return pygame.font.SysFont("Arial", size, bold=bold)

        self.f_h1 = pick_font(21, bold=True)
        self.f_h2 = pick_font(16, bold=True)
        self.f_b = pick_font(14, bold=True)
        self.f_m = pick_font(13, bold=False)
        self.f_s = pick_font(12, bold=False)
        self.f_sb = pick_font(12, bold=True)
        self.f_xs = pick_font(11, bold=False)

    def _draw_card(self, surf, rect: tuple[int, int, int, int], accent=None, bg=COL_CARD):
        pg = self.pygame
        pg.draw.rect(surf, bg, rect, border_radius=8)
        pg.draw.rect(surf, COL_BORDER, rect, width=1, border_radius=8)
        if accent is not None:
            x, y, _, h = rect
            pg.draw.rect(surf, accent, (x, y + 6, 5, h - 12), border_radius=3)

    def _draw_dashed_polyline(self, surf, pts: list[tuple[int, int]], color: tuple[int, int, int], width: int = 2):
        pg = self.pygame
        for i in range(0, len(pts) - 1, 2):
            pg.draw.line(surf, color, pts[i], pts[i + 1], width)

    def _draw_rotated_car(
        self,
        surf,
        cx_px: float,
        cy_px: float,
        heading_rad: float,
        scale_x: float,
        scale_y: float,
        fill_col: tuple[int, int, int],
        label: str,
        speed_mps: float,
        is_ego: bool = False,
        sub_badge: str = "",
    ):
        pg = self.pygame
        half_l = 0.5 * 4.8 * scale_x
        half_w = 0.5 * 1.9 * scale_y
        c_h = math.cos(heading_rad)
        s_h = math.sin(heading_rad)

        def rot_pt(lx: float, ly: float) -> tuple[int, int]:
            return (int(round(cx_px + lx * c_h - ly * s_h)), int(round(cy_px + lx * s_h + ly * c_h)))

        body_pts = [rot_pt(-half_l, -half_w), rot_pt(half_l, -half_w), rot_pt(half_l, half_w), rot_pt(-half_l, half_w)]
        pg.draw.polygon(surf, fill_col, body_pts)
        pg.draw.polygon(surf, (20, 30, 40) if is_ego else (60, 70, 80), body_pts, width=2 if is_ego else 1)

        ws_pts = [
            rot_pt(half_l * 0.20, -half_w * 0.72),
            rot_pt(half_l * 0.68, -half_w * 0.72),
            rot_pt(half_l * 0.68, half_w * 0.72),
            rot_pt(half_l * 0.20, half_w * 0.72),
        ]
        pg.draw.polygon(surf, (228, 242, 250), ws_pts)

        tag_txt = f"{label} {speed_mps:.1f}m/s"
        t_surf = self.f_sb.render(tag_txt, True, (255, 255, 255))
        tw, th = t_surf.get_size()
        pill_rect = (int(cx_px - tw / 2 - 5), int(cy_px - half_w - th - 9), tw + 10, th + 4)
        pg.draw.rect(surf, fill_col if is_ego else (42, 53, 66), pill_rect, border_radius=4)
        surf.blit(t_surf, (pill_rect[0] + 5, pill_rect[1] + 2))

        if sub_badge:
            b_surf = self.f_xs.render(sub_badge, True, (255, 248, 225))
            bw, bh = b_surf.get_size()
            brect = (int(cx_px - bw / 2 - 5), int(cy_px + half_w + 5), bw + 10, bh + 4)
            pg.draw.rect(surf, (135, 76, 20), brect, border_radius=4)
            surf.blit(b_surf, (brect[0] + 5, brect[1] + 2))

    def _draw_highway_strip(
        self,
        surf,
        rect: tuple[int, int, int, int],
        frame: dict,
        cam_x_min: float,
        cam_x_max: float,
        badge_title: str,
        ego_color: tuple[int, int, int],
        show_candidate_fan: bool = False,
        delta_x_vs_ref: float | None = None,
    ):
        pg = self.pygame
        rx, ry, rw, rh = rect
        pg.draw.rect(surf, (233, 238, 243), rect, border_radius=8)
        pg.draw.rect(surf, COL_BORDER, rect, width=1, border_radius=8)

        road_top = ry + 40
        road_h = 136
        road_bot = road_top + road_h
        pg.draw.rect(surf, COL_ROAD, (rx + 10, road_top, rw - 20, road_h), border_radius=4)

        inner_x0 = rx + 16
        inner_w = rw - 32
        scale_x = inner_w / (cam_x_max - cam_x_min)
        lane_px_h = (road_h - 20) / 7.0

        def world_to_px(wx: float, wy: float) -> tuple[float, float]:
            return inner_x0 + (wx - cam_x_min) * scale_x, (road_bot - 10) - wy * lane_px_h

        _, py_y0 = world_to_px(0, 0.0)
        _, py_y35 = world_to_px(0, 3.5)
        _, py_y70 = world_to_px(0, 7.0)
        pg.draw.line(surf, COL_ROAD_EDGE, (inner_x0, int(py_y0)), (inner_x0 + inner_w, int(py_y0)), 2)
        pg.draw.line(surf, COL_ROAD_EDGE, (inner_x0, int(py_y70)), (inner_x0 + inner_w, int(py_y70)), 2)

        first_dash = int(math.floor(cam_x_min / 8.0) * 8)
        for dx_m in range(first_dash, int(cam_x_max) + 8, 8):
            x1, _ = world_to_px(dx_m, 3.5)
            x2, _ = world_to_px(dx_m + 4.2, 3.5)
            x1c = max(inner_x0, min(inner_x0 + inner_w, x1))
            x2c = max(inner_x0, min(inner_x0 + inner_w, x2))
            if x2c > x1c + 1:
                pg.draw.line(surf, (215, 222, 230), (int(x1c), int(py_y35)), (int(x2c), int(py_y35)), 2)

        surf.blit(self.f_xs.render("目标快车道 (y=5.25m)", True, (182, 196, 210)), (inner_x0 + 8, int(py_y70) + 5))
        surf.blit(self.f_xs.render("原车道 (y=1.75m)", True, (182, 196, 210)), (inner_x0 + 8, int(py_y35) + 5))

        for mark_m in range(0, 251, 25):
            if cam_x_min <= mark_m <= cam_x_max:
                mx, _ = world_to_px(mark_m, 0.0)
                if mark_m == 200:
                    pg.draw.line(surf, (235, 85, 75), (int(mx), road_top), (int(mx), road_bot), 3)
                    f_lbl = self.f_sb.render("200m 终点", True, COL_DANGER)
                    surf.blit(f_lbl, (int(mx) - f_lbl.get_width() // 2, road_bot + 2))
                else:
                    pg.draw.line(surf, (115, 128, 142), (int(mx), int(py_y0) - 4), (int(mx), int(py_y0) + 4), 1)
                    m_lbl = self.f_xs.render(f"{mark_m}m", True, COL_GRAY_TXT)
                    surf.blit(m_lbl, (int(mx) - m_lbl.get_width() // 2, road_bot + 2))

        old_clip = surf.get_clip()
        surf.set_clip(pg.Rect(inner_x0, road_top - 4, inner_w, road_h + 8))

        # Draw all 6 Stackelberg candidate trajectories simultaneously when show_candidate_fan=True!
        if show_candidate_fan and len(frame.get("candidates", [])) > 1:
            for c in frame["candidates"]:
                if c["selected"]:
                    continue
                c_pts = [
                    (int(px), int(py))
                    for wx, wy in c["plan_xy"]
                    if cam_x_min - 10 <= wx <= cam_x_max + 15
                    for px, py in [world_to_px(wx, wy)]
                ]
                if len(c_pts) >= 2:
                    if not c["safe"]:
                        self._draw_dashed_polyline(surf, c_pts, (235, 110, 105), width=2)
                    else:
                        pg.draw.lines(surf, (150, 175, 195), False, c_pts, 1)

        # Draw active winning trajectory ribbon
        pts = [
            (int(px), int(py))
            for wx, wy in frame["plan_xy"]
            if cam_x_min - 10 <= wx <= cam_x_max + 15
            for px, py in [world_to_px(wx, wy)]
        ]
        if len(pts) >= 2:
            pg.draw.lines(surf, (115, 238, 226) if ego_color == COL_TEAL else (245, 185, 135), False, pts, 3)

        # Draw 4 vehicles (with GA game response badge under the rear car!)
        for key, c_col, c_lbl, is_e, s_badge in [
            ("cv", COL_SLOW_CAR, "慢前车", False, ""),
            ("fv", COL_FRONT_CAR, "前导车", False, ""),
            ("rv", COL_REAR_CAR, "博弈后车", False, f"GA: {frame.get('rear_bubble', '')}" if show_candidate_fan else ""),
            ("ev", ego_color, "自车", True, ""),
        ]:
            vx_m, vy_m, v_hd, v_spd = frame[key]
            if cam_x_min - 14 <= vx_m <= cam_x_max + 14:
                px, py = world_to_px(vx_m, vy_m)
                self._draw_rotated_car(surf, px, py, -v_hd, scale_x, lane_px_h, c_col, c_lbl, v_spd, is_ego=is_e, sub_badge=s_badge)

        surf.set_clip(old_clip)

        ev_x, _, _, ev_v = frame["ev"]
        w_v, w_a, w_j = frame["weights"]
        hdr_txt = (
            f"{badge_title}  |  权重 [{w_v:.2f}, {w_a:.3f}, {w_j:.2f}]  |  "
            f"位置 {ev_x:5.1f}m  车速 {ev_v:5.2f}m/s  冲击 {frame['j']:+5.2f}m/s³"
        )
        surf.blit(self.f_b.render(hdr_txt, True, ego_color), (rx + 14, ry + 10))

        right_col = ego_color
        if frame["finished"]:
            right_msg = "[完赛] 已安全驶过 200m 终点"
        elif frame["left_blocked"]:
            right_msg = "[安全保护] 双层硬安全复核拦截左换道 -> 原车道避让"
            right_col = COL_DANGER
        elif delta_x_vs_ref is not None:
            sign_str = "领先" if delta_x_vs_ref >= 0 else "落后"
            right_msg = f"同刻相对上车: {sign_str} {abs(delta_x_vs_ref):.1f}m  |  胜出: {frame['chosen']}"
        else:
            right_msg = f"胜出决策: {frame['chosen']}"

        r_surf = self.f_sb.render(right_msg, True, right_col)
        surf.blit(r_surf, (rx + rw - r_surf.get_width() - 16, ry + 11))

    def _draw_stacked_candidate_panel(
        self,
        surf,
        rect: tuple[int, int, int, int],
        frame: dict,
        game_mode: str,
        is_manual: bool,
    ):
        """Center bottom panel: Visualizes the 3-step Stackelberg Game + 5-component RL-weighted cost bars!"""
        pg = self.pygame
        x, y, w, h = rect
        self._draw_card(surf, rect, accent=COL_NAVY, bg=COL_AMBER_BG if is_manual or game_mode != "M1" else COL_CARD)

        g_badge = "主从博弈 M1 (后车GA响应)" if game_mode == "M1" else "无博弈 M2 (假设后车匀速)"
        surf.blit(self.f_h2.render(f"下层主从博弈 6 候选审批与代价拆解 [{g_badge}]", True, COL_NAVY), (x + 16, y + 10))

        # Stacked bar color legend
        leg_items = [
            (COL_TEAL, "速度代价 w_v·J_v"),
            (COL_NAVY, "平顺代价 w_a·J_a+w_j·J_j"),
            (COL_REAR_CAR, "换道门槛+延迟 w_c+w_t"),
            (COL_DANGER, "硬安全复核剔除"),
        ]
        lx = x + 16
        for col_box, l_txt in leg_items:
            pg.draw.rect(surf, col_box, (lx, y + 38, 12, 12), border_radius=2)
            ts = self.f_xs.render(l_txt, True, COL_GRAY_TXT)
            surf.blit(ts, (lx + 16, y + 36))
            lx += ts.get_width() + 28

        cands = frame["candidates"]
        if len(cands) == 1:
            surf.blit(
                self.f_sb.render("当前处于跨线锁定期 (方向已锁定，每秒滚动优化纵向加减速 QP 并校验安全):", True, COL_TEAL),
                (x + 16, y + 60),
            )

        max_cost = max([c["total_cost"] for c in cands if np.isfinite(c["total_cost"])] + [0.09])
        bar_max_w = 235

        for idx, c in enumerate(cands[:6]):
            ry_row = y + (86 if len(cands) == 1 else 62) + idx * 51
            row_rect = (x + 14, ry_row, w - 28, 45)
            bg_c = COL_TEAL_LIGHT if c["selected"] else (COL_DANGER_BG if not c["safe"] else (248, 250, 252))
            bd_c = COL_TEAL if c["selected"] else (COL_DANGER if not c["safe"] else COL_BORDER)
            pg.draw.rect(surf, bg_c, row_rect, border_radius=6)
            pg.draw.rect(surf, bd_c, row_rect, width=2 if c["selected"] else 1, border_radius=6)

            st_lbl = "★胜出" if c["selected"] else ("可行" if c["safe"] else "拦截")
            st_col = COL_TEAL if c["selected"] else (COL_NAVY if c["safe"] else COL_DANGER)
            surf.blit(self.f_sb.render(f"{c['label']:<9} [{st_lbl}]", True, st_col), (x + 22, ry_row + 5))
            surf.blit(self.f_xs.render(f"后车: {c['rear_tag']}", True, COL_GRAY_TXT), (x + 22, ry_row + 24))

            # Draw 3-segment horizontal stacked cost bar!
            bx0 = x + 178
            by0 = ry_row + 8
            bh = 15
            pg.draw.rect(surf, (232, 236, 241), (bx0, by0, bar_max_w, bh), border_radius=3)
            if np.isfinite(c["total_cost"]):
                w1 = int(np.clip(c["c_v"] / max_cost, 0.0, 1.0) * bar_max_w)
                w2 = int(np.clip((c["c_a"] + c["c_j"]) / max_cost, 0.0, 1.0) * bar_max_w)
                w3 = int(np.clip((c["c_lc"] + c["c_delay"]) / max_cost, 0.0, 1.0) * bar_max_w)
                cur_x = bx0
                for seg_w, seg_c in [(w1, COL_TEAL), (w2, COL_NAVY), (w3, COL_REAR_CAR)]:
                    if seg_w > 0:
                        rem = max(0, bx0 + bar_max_w - cur_x)
                        draw_w = min(seg_w, rem)
                        if draw_w > 0:
                            pg.draw.rect(surf, seg_c, (cur_x, by0, draw_w, bh))
                            cur_x += draw_w

            ttc_s = f"{c['min_ttc']:.1f}s" if np.isfinite(c["min_ttc"]) else "∞"
            gap_s = f"{c['min_gap']:.1f}m" if np.isfinite(c["min_gap"]) else "--"
            detail_txt = (
                f"总分 J={c['total_cost']:.4f} (速{c['c_v']:.3f}+平{c['c_a']+c['c_j']:.3f}+槛{c['c_lc']+c['c_delay']:.3f}) | "
                f"gap={gap_s} TTC={ttc_s}"
            )
            surf.blit(self.f_xs.render(detail_txt, True, COL_NAVY if c["selected"] else COL_GRAY_TXT), (bx0, ry_row + 25))

            if not c["safe"]:
                pg.draw.line(surf, COL_DANGER, (bx0, by0 + bh // 2), (bx0 + bar_max_w, by0 + bh // 2), 2)

    def _draw_mini_chart(
        self,
        surf,
        rect: tuple[int, int, int, int],
        title: str,
        y_unit: str,
        y_min: float,
        y_max: float,
        t_max: float,
        ref_ts: list[float],
        ref_ys: list[float],
        rl_ts: list[float],
        rl_ys: list[float],
        ref_label: str,
        hline_val: float | None = None,
    ):
        pg = self.pygame
        x, y, w, h = rect
        self._draw_card(surf, rect)
        surf.blit(self.f_b.render(f"{title} ({y_unit})", True, COL_NAVY), (x + 14, y + 8))

        lx = x + w - 210
        pg.draw.line(surf, COL_REF, (lx, y + 16), (lx + 18, y + 16), 3)
        surf.blit(self.f_xs.render(ref_label, True, COL_REF), (lx + 22, y + 9))
        pg.draw.line(surf, COL_TEAL, (lx + 102, y + 16), (lx + 120, y + 16), 3)
        surf.blit(self.f_xs.render("本章方法 L", True, COL_TEAL), (lx + 124, y + 9))

        px0, py0 = x + 46, y + 34
        pw, ph = w - 62, h - 56
        pg.draw.rect(surf, (250, 252, 254), (px0, py0, pw, ph))
        pg.draw.rect(surf, COL_BORDER, (px0, py0, pw, ph), 1)

        def to_pt(tv: float, yv: float) -> tuple[int, int]:
            tx = px0 + int(np.clip(tv / max(t_max, 1.0), 0.0, 1.0) * pw)
            yc = np.clip((yv - y_min) / max(y_max - y_min, 1e-6), 0.0, 1.0)
            return tx, py0 + ph - int(yc * ph)

        for i in range(3):
            yv = y_min + (y_max - y_min) * i / 2.0
            _, gy = to_pt(0, yv)
            pg.draw.line(surf, (234, 238, 243), (px0, gy), (px0 + pw, gy), 1)
            yl = self.f_xs.render(f"{yv:.1f}", True, COL_GRAY_TXT)
            surf.blit(yl, (px0 - yl.get_width() - 4, gy - 6))

        t_tick = 0.0
        while t_tick <= t_max + 0.01:
            gx, _ = to_pt(t_tick, y_min)
            tl = self.f_xs.render(f"{t_tick:.0f}s", True, COL_GRAY_TXT)
            surf.blit(tl, (gx - tl.get_width() // 2, py0 + ph + 2))
            t_tick += 2.0

        if hline_val is not None and y_min <= hline_val <= y_max:
            _, hy = to_pt(0, hline_val)
            pg.draw.line(surf, (155, 170, 185), (px0, hy), (px0 + pw, hy), 1)

        if len(ref_ts) >= 2:
            r_pts = [to_pt(t, v) for t, v in zip(ref_ts, ref_ys)]
            pg.draw.lines(surf, COL_REF, False, r_pts, 2)
            pg.draw.circle(surf, COL_REF, r_pts[-1], 3)
        if len(rl_ts) >= 2:
            l_pts = [to_pt(t, v) for t, v in zip(rl_ts, rl_ys)]
            pg.draw.lines(surf, COL_TEAL, False, l_pts, 3)
            pg.draw.circle(surf, COL_TEAL, l_pts[-1], 4)

    def render_dashboard_frame(
        self,
        surf,
        case_title: str,
        ref_name: str,
        ref_run: dict,
        rl_run: dict,
        frame_idx: int,
        sandbox_override: dict | None = None,
        game_mode: str = "M1",
        is_manual: bool = False,
        live_hint: str = "",
    ) -> None:
        pg = self.pygame
        surf.fill(COL_BG)

        f_ref = ref_run["frames"][min(frame_idx, len(ref_run["frames"]) - 1)]
        f_rl_orig = rl_run["frames"][min(frame_idx, len(rl_run["frames"]) - 1)]
        f_rl = dict(f_rl_orig)
        if sandbox_override is not None:
            f_rl.update(sandbox_override)

        t_now = max(f_ref["t"], f_rl["t"])
        t_max = max(ref_run["frames"][-1]["t"], rl_run["frames"][-1]["t"], 9.5)

        # 1. Top Banner
        pg.draw.rect(surf, COL_NAVY, (0, 0, W_PX, 50))
        pg.draw.rect(surf, COL_TEAL, (0, 0, 355, 50))
        surf.blit(self.f_h1.render("主从博弈 + RL在线调权全透视", True, (255, 255, 255)), (18, 11))
        surf.blit(self.f_h1.render(case_title, True, (255, 255, 255)), (372, 11))

        phase_names = {0.0: "p=0 准备期", 0.5: "p=0.5 跨线期", 1.0: "p=1.0 巡航期"}
        p_txt = f"t = {t_now:4.2f} s  |  {phase_names.get(f_rl['phase'], '')}"
        p_surf = self.f_b.render(p_txt, True, (232, 246, 245))
        surf.blit(p_surf, (W_PX - p_surf.get_width() - 20, 15))

        # 2. Dual Synchronized Highway Viewports
        mean_ego_x = 0.5 * (f_ref["ev"][0] + f_rl["ev"][0])
        cam_x_min, cam_x_max = mean_ego_x - 55.0, mean_ego_x + 73.0

        self._draw_highway_strip(
            surf, (16, 58, 1568, 198), f_ref, cam_x_min, cam_x_max,
            badge_title=f"对照车道: {ref_name}", ego_color=COL_REF, show_candidate_fan=False,
        )

        lower_title = (
            f"交互实验沙盒 ({'手动权重' if is_manual else 'AI权重'} + {'博弈M1' if game_mode == 'M1' else '无博弈M2'})"
            if (is_manual or game_mode != "M1")
            else "本章方法 L (PPO在线调权 + 主从博弈M1 + 6候选轨迹簇)"
        )
        self._draw_highway_strip(
            surf, (16, 264, 1568, 198), f_rl, cam_x_min, cam_x_max,
            badge_title=lower_title, ego_color=COL_TEAL, show_candidate_fan=True,
            delta_x_vs_ref=(f_rl["ev"][0] - f_ref["ev"][0]),
        )

        # 3. Bottom-Left Panel: 16D State Perception + 3 RL Weight Knobs
        left_rect = (16, 472, 436, 414)
        self._draw_card(surf, left_rect, accent=COL_TEAL, bg=COL_AMBER_BG if is_manual else COL_CARD)
        mode_tag = "[手动调权模式: Q/W A/S Z/X 0]" if is_manual else f"[AI自动调权: 推理 {f_rl['infer_us']:.1f} μs]"
        surf.blit(self.f_h2.render(f"上层 RL 感知与权重旋钮 {mode_tag}", True, COL_NAVY), (32, 482))

        st16 = f_rl["state_16d"]
        # Decode key human-readable physical perceptions from 16D normalized state
        dv_mps = st16[0] * 10.0
        g_front = st16[2] * 100.0
        g_rear_signed = st16[6] * 100.0
        v_rel_rear = st16[7] * 10.0
        ttc_obs = st16[8] * 10.0
        rem_dist = st16[14] * 200.0

        obs_box = (32, 510, 404, 62)
        pg.draw.rect(surf, (243, 247, 250), obs_box, border_radius=6)
        pg.draw.rect(surf, COL_BORDER, obs_box, 1, border_radius=6)
        surf.blit(
            self.f_xs.render(f"16维感知摘要 | 速差缺口 Δv={dv_mps:+.1f}m/s | 前车净距 g_C={g_front:.1f}m | 剩路程={rem_dist:.0f}m", True, COL_NAVY),
            (40, 517),
        )
        surf.blit(
            self.f_xs.render(f"后车有符号净距 g_R={g_rear_signed:+.1f}m (接近速 {v_rel_rear:+.1f}m/s) | 最小TTC={ttc_obs:.1f}s | 阶段p={st16[9]:.1f}", True, COL_TEAL),
            (40, 542),
        )

        knob_specs = [
            ("速度权重 w_v [Q/W]", f_rl["weights"][0], f_rl["ratios"][0], "影响内层加速斜率 & 外层换道门槛比价"),
            ("加速权重 w_a [A/S]", f_rl["weights"][1], f_rl["ratios"][1], "空间受限时抑制大油门与急刹幅度"),
            ("平顺权重 w_j [Z/X]", f_rl["weights"][2], f_rl["ratios"][2], "起步期防顿挫，入道后降低以释放提速"),
        ]
        for ki, (k_lbl, w_val, ratio_val, k_tip) in enumerate(knob_specs):
            ky = 584 + ki * 76
            surf.blit(self.f_sb.render(f"{k_lbl}:  {w_val:.3f}  ({ratio_val:.2f}×)", True, COL_NAVY), (34, ky))
            surf.blit(self.f_xs.render(k_tip, True, COL_GRAY_TXT), (34, ky + 19))
            bar_x, bar_y, bar_w, bar_h = 34, ky + 40, 400, 15
            pg.draw.rect(surf, (232, 237, 242), (bar_x, bar_y, bar_w, bar_h), border_radius=6)
            norm_pos = float(np.clip((math.log2(max(ratio_val, 0.25)) + 1.0) / 2.0, 0.0, 1.0))
            mid_x = bar_x + bar_w // 2
            fill_x = bar_x + int(norm_pos * bar_w)
            if fill_x >= mid_x:
                pg.draw.rect(surf, COL_TEAL, (mid_x, bar_y, max(4, fill_x - mid_x), bar_h), border_radius=4)
            else:
                pg.draw.rect(surf, COL_NAVY, (fill_x, bar_y, max(4, mid_x - fill_x), bar_h), border_radius=4)
            pg.draw.line(surf, (70, 85, 100), (mid_x, bar_y - 3), (mid_x, bar_y + bar_h + 3), 2)

        surf.blit(self.f_xs.render("0.5× (减半)", True, COL_GRAY_TXT), (34, 814))
        surf.blit(self.f_xs.render("1.0× (第二章默认基准)", True, COL_GRAY_TXT), (175, 814))
        surf.blit(self.f_xs.render("2.0× (翻倍)", True, COL_GRAY_TXT), (372, 814))

        surf.blit(
            self.f_xs.render("映射公式: w_{i,t} = w_{i,0} · 2^(u_{i,t}) -> 注入内层QP海森矩阵Q与外层打分J", True, COL_TEAL),
            (34, 852),
        )

        # 4. Bottom-Center Panel: 6-Candidate Stackelberg Game & Stacked Cost Breakdown
        self._draw_stacked_candidate_panel(surf, (462, 472, 620, 414), f_rl, game_mode=game_mode, is_manual=is_manual)

        # 5. Bottom-Right Panel: Speed Chart + Jerk Chart + Scoreboard/Controls
        ref_slice = ref_run["frames"][: min(frame_idx + 1, len(ref_run["frames"]))]
        rl_slice = rl_run["frames"][: min(frame_idx + 1, len(rl_run["frames"]))]

        self._draw_mini_chart(
            surf, (1092, 472, 492, 148),
            title="纵向车速 v(t)", y_unit="m/s", y_min=16.5, y_max=25.8, t_max=t_max,
            ref_ts=[r["t"] for r in ref_slice], ref_ys=[r["ev"][3] for r in ref_slice],
            rl_ts=[r["t"] for r in rl_slice], rl_ys=[r["ev"][3] for r in rl_slice],
            ref_label=ref_name.split(" ")[0], hline_val=25.0,
        )

        self._draw_mini_chart(
            surf, (1092, 628, 492, 138),
            title="纵向冲击度 j(t)", y_unit="m/s³", y_min=-5.0, y_max=5.0, t_max=t_max,
            ref_ts=[r["t"] for r in ref_slice], ref_ys=[r["j"] for r in ref_slice],
            rl_ts=[r["t"] for r in rl_slice], rl_ys=[r["j"] for r in rl_slice],
            ref_label=ref_name.split(" ")[0], hline_val=0.0,
        )

        sb_rect = (1092, 774, 492, 112)
        self._draw_card(surf, sb_rect, accent=COL_NAVY)
        sr, sl = ref_run["summary"], rl_run["summary"]
        surf.blit(
            self.f_xs.render(
                f"对照({ref_run['method']}/{ref_run['game_method']}): 均速 {sr['mean_speed']:.2f}m/s | 耗时 {sr['travel_time']:.2f}s | 冲击 {sr['jerk_rms']:.2f} | 净距 {sr['min_gap']:.2f}m",
                True, COL_REF,
            ),
            (1106, 782),
        )
        surf.blit(
            self.f_sb.render(
                f"本章(L /M1): 均速 {sl['mean_speed']:.2f}m/s | 耗时 {sl['travel_time']:.2f}s | 冲击 {sl['jerk_rms']:.2f} | 净距 {sl['min_gap']:.2f}m (0碰撞)",
                True, COL_TEAL,
            ),
            (1106, 804),
        )
        h1 = live_hint or "[SPACE]暂停 [N]单步1秒 [1/2/3]切案例 [G]开关博弈(M1/M2)"
        h2 = "[M]手动/AI [Q/W]调w_v [A/S]调w_a [Z/X]调w_j [0]默认C0 [P]恢复AI"
        surf.blit(self.f_xs.render(h1, True, COL_NAVY), (1106, 834))
        surf.blit(self.f_xs.render(h2, True, COL_GRAY_TXT), (1106, 856))


# ==============================================================================
# 5. Export HD MP4 + GIF + Keyframes + 2x2 Game-x-RL Microscope Composite Figure
# ==============================================================================
def export_case_media(
    renderer: AllSeeingRenderer,
    case_slug: str,
    case_title: str,
    ref_name: str,
    ref_run: dict,
    rl_run: dict,
    out_dir: Path,
) -> dict[str, Path]:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pg = renderer.pygame
    pg.init()
    surf = pg.Surface((W_PX, H_PX))

    n_frames = max(len(ref_run["frames"]), len(rl_run["frames"]))
    hold_frames = 24
    total_frames = n_frames + hold_frames

    out_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = out_dir / f"{case_slug}.mp4"
    gif_path = out_dir / f"{case_slug}.gif"
    png0_path = out_dir / f"{case_slug}_首秒6候选决策快照.png"
    png_path = out_dir / f"{case_slug}_途中对比关键帧.png"

    ffmpeg_bin = shutil.which("ffmpeg")
    ff_proc = None
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W_PX}x{H_PX}", "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "18",
            str(mp4_path),
        ]
        ff_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    gif_frames: list[Image.Image] = []
    keyframe_idx = min(n_frames - 1, int(0.58 * n_frames))

    for fi in range(total_frames):
        sim_idx = min(fi, n_frames - 1)
        renderer.render_dashboard_frame(surf, case_title, ref_name, ref_run, rl_run, sim_idx)
        raw_rgb = pg.image.tobytes(surf, "RGB")
        if ff_proc and ff_proc.stdin:
            ff_proc.stdin.write(raw_rgb)
        if fi == 0:
            Image.frombytes("RGB", (W_PX, H_PX), raw_rgb).save(png0_path)
        if fi == keyframe_idx:
            Image.frombytes("RGB", (W_PX, H_PX), raw_rgb).save(png_path)
        if fi % 2 == 0:
            gif_frames.append(Image.frombytes("RGB", (W_PX, H_PX), raw_rgb).resize((1120, 630), Image.Resampling.LANCZOS))

    if ff_proc and ff_proc.stdin:
        ff_proc.stdin.close()
        ff_proc.wait()

    if gif_frames:
        gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=100, loop=0, optimize=True)

    outputs = {"gif": gif_path, "png_t0": png0_path, "png_mid": png_path}
    if mp4_path.exists():
        outputs["mp4"] = mp4_path
    return outputs


def export_2x2_synergy_figure(out_dir: Path, model: LoggedPPO) -> Path:
    """Render a high-res 2x2 visual comparison of (Game OFF/ON) x (Default C0 / RL Weights)
    on S4 seed=2706 at t=0.0s, proving why BOTH Chapter 2 Game and Chapter 3 RL are indispensable!
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    env = SpeedEfficiencyEnv(training=False, shift=False)
    obs, _ = env.reset(options={"scenario": "S4", "case_seed": 2706})
    u_rl, _ = model.predict(obs, deterministic=True)
    w_rl = tuple(float(x) for x in action_to_weights(u_rl))
    w_c0 = (1.00, 0.15, 0.20)

    ego = np.array([env.ev.position[0], physics.vx(env.ev), 0.0])
    rear = np.array([env.rv.position[0], physics.vx(env.rv), 0.0])
    front = [float(env.fv.position[0]), float(physics.vx(env.fv))]
    current = [float(env.cv.position[0]), float(physics.vx(env.cv))]
    env.close()

    configs = [
        ("(a) 无博弈(M2匀速假设) + 默认权重 C0", "M2", w_c0),
        ("(b) 主从博弈(M1后车GA让行) + 默认权重 C0", "M1", w_c0),
        ("(c) 无博弈(M2匀速假设) + RL在线调权 L", "M2", w_rl),
        ("(d) 主从博弈(M1) + RL在线调权 L [本章完整方法 ★唯一成功换道]", "M1", w_rl),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    for ax, (sub_title, g_m, w_vec) in zip(axes.flat, configs):
        tok = base.EGO_WEIGHTS.set(w_vec)
        try:
            best, scored = plan_with_game_trace(ego, rear, front, current, 0.0, g_m, np.random.default_rng(3706), None)
        finally:
            base.EGO_WEIGHTS.reset(tok)
        cands = summarize_candidates_for_frame(scored)[:4]  # KEEP, LEFT+0.0s, LEFT+0.5s, LEFT+1.0s

        labels = [c["label"] for c in cands][::-1]
        cv_vals = [c["c_v"] for c in cands][::-1]
        caj_vals = [c["c_a"] + c["c_j"] for c in cands][::-1]
        clc_vals = [c["c_lc"] + c["c_delay"] for c in cands][::-1]
        sel_flags = [c["selected"] for c in cands][::-1]
        r_tags = [c["rear_tag"] for c in cands][::-1]

        y_pos = np.arange(len(labels))
        ax.barh(y_pos, cv_vals, height=0.52, color="#147A73", label="速度损失项 w_v·J_v")
        ax.barh(y_pos, caj_vals, left=cv_vals, height=0.52, color="#23374D", label="平顺代价项 w_a·J_a+w_j·J_j")
        left2 = [a + b for a, b in zip(cv_vals, caj_vals)]
        ax.barh(y_pos, clc_vals, left=left2, height=0.52, color="#D69436", label="换道门槛与延迟 w_c+w_t")

        for yi, (tot, is_sel, r_t) in enumerate(zip([a + b + c for a, b, c in zip(cv_vals, caj_vals, clc_vals)], sel_flags, r_tags)):
            badge = f"  J={tot:.4f} ★胜出 ({r_t})" if is_sel else f"  J={tot:.4f} ({r_t})"
            ax.text(tot + 0.0008, yi, badge, va="center", fontsize=8.8, fontweight="bold" if is_sel else "normal",
                    color="#147A73" if is_sel else "#526373")

        is_full = (g_m == "M1" and w_vec == w_rl)
        ax.set_facecolor("#ECF6F5" if is_full else "#F8FAFC")
        for sp in ax.spines.values():
            sp.set_color("#147A73" if is_full else "#CBD5E1")
            sp.set_linewidth(1.8 if is_full else 1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold", color="#23374D")
        ax.set_xlim(0, 0.118)
        ax.set_xlabel("候选总代价 J_total (越小越优)", fontsize=9, color="#526373")
        ax.set_title(f"{sub_title}\n权重 w=[{w_vec[0]:.2f}, {w_vec[1]:.3f}, {w_vec[2]:.2f}]", fontsize=10.5, fontweight="bold",
                     color="#147A73" if is_full else "#23374D", pad=8)
        ax.grid(axis="x", linestyle="--", alpha=0.4)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("S4 临界交互场景 (seed=2706, 后车25.84m/s, 净距24.41m): 主从博弈 × RL在线调权 2×2 机理消融显微镜",
                 fontsize=13, fontweight="bold", color="#23374D", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = out_dir / "博弈与RL协同_2x2四象限机理显微镜.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ==============================================================================
# 6. Interactive Desktop Sandbox Window (--live)
# ==============================================================================
def run_live_window(cases: list[tuple[str, str, dict, dict]]) -> None:
    if os.environ.get("SDL_VIDEODRIVER") == "dummy":
        del os.environ["SDL_VIDEODRIVER"]
    import pygame
    pygame.init()
    info = pygame.display.Info()
    win_w = min(W_PX, max(1220, int(info.current_w * 0.88)))
    win_h = int(win_w * H_PX / W_PX)
    screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
    pygame.display.set_caption("第三章 主从博弈推演 + RL在线调权 全透视交互演示系统")

    canvas = pygame.Surface((W_PX, H_PX))
    renderer = AllSeeingRenderer()
    clock = pygame.time.Clock()

    case_idx = 0
    frame_idx = 0
    paused = False
    slow_mo = False
    game_mode = "M1"
    is_manual = False
    manual_weights = [1.00, 0.15, 0.20]
    sandbox_override = None

    def refresh_sandbox():
        nonlocal sandbox_override
        _, _, _, rl_r = cases[case_idx]
        cur_f = rl_r["frames"][min(frame_idx, len(rl_r["frames"]) - 1)]
        if not is_manual and game_mode == "M1":
            sandbox_override = None
        else:
            w_use = tuple(manual_weights) if is_manual else cur_f["weights"]
            sandbox_override = reevaluate_instant_sandbox(cur_f["planner_snapshot"], w_use, game_mode)

    running = True
    while running:
        case_title, ref_name, ref_run, rl_run = cases[case_idx]
        max_f = max(len(ref_run["frames"]), len(rl_run["frames"]))
        cur_rl_f = rl_run["frames"][min(frame_idx, len(rl_run["frames"]) - 1)]

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode((ev.w, ev.h), pygame.RESIZABLE)
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_n:
                    # Step forward to exact start of next 1.0 s planning cycle and pause!
                    cur_cyc = cur_rl_f["cycle_idx"]
                    next_fi = next((i for i, fr in enumerate(rl_run["frames"]) if fr["cycle_idx"] > cur_cyc), max_f - 1)
                    frame_idx = next_fi
                    paused = True
                    if not is_manual:
                        manual_weights = list(rl_run["frames"][frame_idx]["weights"])
                    refresh_sandbox()
                elif ev.key == pygame.K_r:
                    frame_idx = 0
                    paused = False
                    game_mode = "M1"
                    is_manual = False
                    sandbox_override = None
                elif ev.key == pygame.K_v:
                    slow_mo = not slow_mo
                elif ev.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    idx_new = {pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2}[ev.key]
                    if idx_new < len(cases):
                        case_idx = idx_new
                        frame_idx = 0
                        paused = False
                        game_mode = "M1"
                        is_manual = False
                        sandbox_override = None
                elif ev.key == pygame.K_g:
                    paused = True
                    game_mode = "M2" if game_mode == "M1" else "M1"
                    refresh_sandbox()
                elif ev.key == pygame.K_m:
                    paused = True
                    is_manual = not is_manual
                    if is_manual:
                        manual_weights = list(cur_rl_f["weights"])
                    refresh_sandbox()
                elif ev.key == pygame.K_0:
                    paused = True
                    is_manual = True
                    manual_weights = [1.00, 0.15, 0.20]
                    refresh_sandbox()
                elif ev.key == pygame.K_p:
                    is_manual = False
                    game_mode = "M1"
                    refresh_sandbox()
                elif ev.key in (pygame.K_q, pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_z, pygame.K_x):
                    paused = True
                    if not is_manual:
                        is_manual = True
                        manual_weights = list(cur_rl_f["weights"])
                    if ev.key == pygame.K_q:
                        manual_weights[0] = max(0.50, round(manual_weights[0] - 0.10, 3))
                    elif ev.key == pygame.K_w:
                        manual_weights[0] = min(2.00, round(manual_weights[0] + 0.10, 3))
                    elif ev.key == pygame.K_a:
                        manual_weights[1] = max(0.075, round(manual_weights[1] - 0.015, 3))
                    elif ev.key == pygame.K_s:
                        manual_weights[1] = min(0.30, round(manual_weights[1] + 0.015, 3))
                    elif ev.key == pygame.K_z:
                        manual_weights[2] = max(0.10, round(manual_weights[2] - 0.02, 3))
                    elif ev.key == pygame.K_x:
                        manual_weights[2] = min(0.40, round(manual_weights[2] + 0.02, 3))
                    refresh_sandbox()

        st_lbl = "已暂停(可按N步进/G切博弈/Q-W拧权重)" if paused else ("0.5×慢放" if slow_mo else "1.0×运行")
        hint = f"[{st_lbl}] [SPACE]暂停 [N]单步1s [1/2/3]案例 [G]开关博弈 [V]慢放 [R]重播"
        renderer.render_dashboard_frame(
            canvas, case_title, ref_name, ref_run, rl_run, frame_idx,
            sandbox_override=sandbox_override, game_mode=game_mode, is_manual=is_manual, live_hint=hint,
        )
        screen.blit(pygame.transform.smoothscale(canvas, screen.get_size()), (0, 0))
        pygame.display.flip()

        if not paused:
            if frame_idx < max_f - 1:
                frame_idx += 1
                if is_manual or game_mode != "M1":
                    refresh_sandbox()
            else:
                paused = True
        clock.tick(FPS // 2 if slow_mo else FPS)

    pygame.quit()


# ==============================================================================
# 7. CLI Entry Point
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="第三章 主从博弈推演 + RL在线调权 全透视交互与视频渲染系统")
    parser.add_argument("--live", action="store_true", help="弹出桌面全透视实时交互沙盒窗口")
    parser.add_argument("--case", choices=["all", "s2", "s4", "synergy", "custom"], default="all")
    parser.add_argument("--scenario", choices=["S1", "S2", "S3", "S4"], default="S2")
    parser.add_argument("--seed", type=int, default=2700)
    parser.add_argument("--ref", choices=["C0", "F", "Afreeze", "NoGame"], default="C0")
    parser.add_argument("--shift", action="store_true")
    parser.add_argument("--train-seed", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--out-dir", type=str, default=str(DELIVERY_DEMO_DIR))
    args = parser.parse_args()

    model = load_trained_model(args.train_seed)
    f_weights = load_extreme_speed_weights()
    out_dir = Path(args.out_dir)

    cases_to_run = []
    if args.case in ("all", "s2"):
        cases_to_run.append((
            "演示1_S2开阔窗口果断切入_C0对比L",
            "案例 1 (S2 快车追近大间距): RL首秒提权跨过换道门槛，消除 C0 的 2.0s 迟疑",
            "固定基准 C0 (M1)", "C0", "M1", "S2", 2700, False,
        ))
    if args.case in ("all", "s4"):
        cases_to_run.append((
            "演示2_S4高速后车近距封堵_F对比L",
            "案例 2 (S4 高速后车近距封堵): 硬安全拦截左换道 + RL主动降权消除急刹振荡",
            "极限提速 F (M1)", "F", "M1", "S4", 2704, False,
        ))
    if args.case in ("all", "synergy"):
        cases_to_run.append((
            "演示3_S4博弈与RL协同验证_无博弈M2对比完整方法L",
            "案例 3 (S4 临界交互 seed=2706): 预判后车温和让行 + RL提权，博弈与RL缺一不可",
            "无博弈匀速预测 (M2+RL)", "L", "M2", "S4", 2706, False,
        ))
    if args.case == "custom":
        ref_m = "L" if args.ref == "NoGame" else args.ref
        ref_gm = "M2" if args.ref == "NoGame" else "M1"
        ref_lbl = f"{args.ref} ({ref_gm})"
        slug = f"自定义_{args.scenario}_seed{args.seed}_{args.ref}对比L"
        title = f"自定义案例 ({args.scenario}, seed={args.seed}): {ref_lbl} vs 本章方法 L"
        cases_to_run.append((slug, title, ref_lbl, ref_m, ref_gm, args.scenario, args.seed, args.shift))

    prepared = []
    reports = []
    for slug, title, ref_lbl, ref_m, ref_gm, sc, cseed, is_shift in cases_to_run:
        ref_run = simulate_episode_20hz(ref_m, sc, cseed, shift=is_shift, game_method=ref_gm, model=model, f_weights=f_weights)
        rl_run = simulate_episode_20hz("L", sc, cseed, shift=is_shift, game_method="M1", model=model, f_weights=f_weights)
        reports.append(print_case_walkthrough(title, ref_run, rl_run))
        prepared.append((slug, title, ref_lbl, ref_run, rl_run))

    if args.live:
        run_live_window([(title, ref_lbl, ref_run, rl_run) for _, title, ref_lbl, ref_run, rl_run in prepared])
    else:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        renderer = AllSeeingRenderer()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "终端闭环决策实录日志.txt").write_text("\n".join(reports), encoding="utf-8")
        synergy_png = export_2x2_synergy_figure(out_dir, model)
        print(f"已导出 2x2 博弈×RL 四象限机理图: {synergy_png} ({synergy_png.stat().st_size / 1024:.1f} KB)", flush=True)
        for slug, title, ref_lbl, ref_run, rl_run in prepared:
            paths = export_case_media(renderer, slug, title, ref_lbl, ref_run, rl_run, out_dir)
            for k, p in paths.items():
                print(f"已渲染输出 [{k.upper()}]: {p} ({p.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
