"""Simple 3D direct log-weight RL wrapper over unmodified Chapter 2 planner & highway-env."""
import csv
import importlib.util
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

from settings import CONFIG, FAIL_PENALTY

HERE = Path(__file__).resolve().parent
ADAPTER = HERE / "physics_adapter.py"
if not ADAPTER.exists():
    ADAPTER = HERE.parent / "chapter3_fair_highway" / "environment.py"
spec = importlib.util.spec_from_file_location("chapter3_physics", ADAPTER)
physics = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = physics
spec.loader.exec_module(physics)

base = physics.base
W0 = np.asarray(CONFIG["base_weights"], dtype=float)
LOG_BOUND = float(CONFIG["log_bound"])
DT = float(CONFIG["dt_sample"])


def action_to_weights(u: np.ndarray) -> np.ndarray:
    u_clipped = np.clip(np.asarray(u, dtype=float), -1.0, 1.0)
    return W0 * np.exp(LOG_BOUND * u_clipped)


def compute_reward_terms(
    rows: list[dict],
    delta_u: np.ndarray,
    is_first_step: bool,
    collision: bool = False,
    deadline: bool = False,
    step_duration: float | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Time-integral step reward: each 0.2 s sample weighted by DT=0.2 s."""
    R = CONFIG["reward"]
    ar = lambda k: np.asarray([r[k] for r in rows], dtype=float)
    v = ar("v")
    a = ar("a")
    j = ar("j")
    tt = ar("ttc")
    gap = ar("gap")

    ev_norm = (CONFIG["desired_speed"] - v) / R["speed_scale"]
    a_norm = a / R["accel_scale"]
    j_eval = j[1:] if is_first_step else j
    j_norm = j_eval / R["jerk_scale"]

    ev_clip = np.clip(ev_norm, -R["speed_clip"], R["speed_clip"])
    a_clip = np.clip(a_norm, -R["accel_clip"], R["accel_clip"])
    j_clip = np.clip(j_norm, -R["jerk_clip"], R["jerk_clip"])

    ttc_def = np.clip((R["ttc_soft"] - tt) / R["ttc_soft"], 0.0, R["safety_clip"])
    gap_def = np.clip((R["gap_soft"] - gap) / R["gap_soft"], 0.0, R["safety_clip"])

    dur = float(len(rows) * DT) if step_duration is None else float(step_duration)

    r_speed = -R["lambda_v"] * float(np.sum(ev_clip ** 2) * DT)
    r_time = -R["lambda_time"] * dur
    r_accel = -R["lambda_a"] * float(np.sum(a_clip ** 2) * DT)
    r_jerk = -R["lambda_j"] * float(np.sum(j_clip ** 2) * DT)
    r_safe = -R["lambda_safe"] * float(np.sum(ttc_def ** 2 + gap_def ** 2) * DT)
    r_delta = 0.0 if is_first_step else -R["lambda_delta"] * float(np.mean(np.asarray(delta_u, dtype=float) ** 2))
    r_term = -float(FAIL_PENALTY) if (collision or deadline) else 0.0

    terms = dict(
        reward_speed=r_speed,
        reward_time=r_time,
        reward_accel=r_accel,
        reward_jerk=r_jerk,
        reward_safe=r_safe,
        reward_delta=r_delta,
        reward_terminal=r_term,
    )
    diagnostics = dict(
        speed_clip_frac=float(np.mean(np.abs(ev_norm) > R["speed_clip"])),
        jerk_clip_frac=float(np.mean(np.abs(j_norm) > R["jerk_clip"])) if len(j_norm) else 0.0,
    )
    return terms, diagnostics


class SpeedEfficiencyEnv(physics.WeightEnv):
    """16D state, 3D direct log-scale weight action [-1, 1]^3."""

    def __init__(self, *args, shift: bool = False, log_path: Path | None = None, **kwargs):
        super().__init__(*args, log_path=None, **kwargs)
        self.shift = bool(shift)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-2.0, 2.0, (16,), dtype=np.float32)
        self.prev_u = np.zeros(3, dtype=float)
        self.step_log_path = log_path
        self.step_handle = None
        self.step_writer = None
        self.reward_sums = {}

    def reset(self, seed=None, options=None):
        self.prev_u = np.zeros(3, dtype=float)
        self.reward_sums = {}
        super().reset(seed=seed, options=options)
        if self.shift:
            p = dict(self.params)
            p["rv"] = p["rv"] + 2.0
            p["gap"] = p["gap"] - 3.0
            p["fv"] = p["fv"] - 1.0
            self.params = p
            self.world.params = p
            self.world.reset(seed=self.case_seed)
            self.ev, self.rv, self.fv, self.cv = self.world.road.vehicles
        return self.observe(), {}

    def observe(self) -> np.ndarray:
        v = physics.vx(self.ev)
        _, tt, _ = self.safety()
        x = float(self.ev.position[0])

        pairs = []
        for car, is_front in [(self.cv, True), (self.fv, True), (self.rv, False)]:
            gap = (car.position[0] - x - base.L) if is_front else (x - car.position[0] - base.L)
            closing = (v - physics.vx(car)) if is_front else (physics.vx(car) - v)
            pairs.extend([
                float(np.clip(gap / 100.0, -1.0, 1.0)),
                float(np.clip(closing / 10.0, -2.0, 2.0)),
            ])

        if self.start is None:
            phase = 0.0
        elif self.now < self.start:
            phase = 0.0
        elif self.now < self.start + 3.0:
            phase = 0.5
        else:
            phase = 1.0
        lat_progress = float(np.clip((float(self.ev.position[1]) - 1.75) / 3.5, -0.5, 1.5))

        obs = [
            float(np.clip((CONFIG["desired_speed"] - v) / 10.0, -2.0, 2.0)),
            float(np.clip(self.last_a / 3.0, -2.0, 2.0)),
            *pairs,
            float(min(tt, 10.0) / 10.0),
            phase,
            lat_progress,
            float(self.prev_u[0]),
            float(self.prev_u[1]),
            float(self.prev_u[2]),
            float(np.clip((CONFIG["episode_distance"] - x) / CONFIG["episode_distance"], 0.0, 1.0)),
            float(np.clip((CONFIG["episode_seconds"] - self.now) / CONFIG["episode_seconds"], 0.0, 1.0)),
        ]
        return np.asarray(obs, dtype=np.float32)

    def advance(self, action, fixed_weights=None):
        obs_before = self.observe()
        is_first_step = (self.block == 0)
        u = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if self.ablation:
            u = np.zeros(3, dtype=float)

        if fixed_weights is None:
            weights = action_to_weights(u)
            delta_u = u - self.prev_u
            next_u = u.copy()
        else:
            weights = np.asarray(fixed_weights, dtype=float)
            next_u = np.clip(np.log(weights / W0) / LOG_BOUND, -1.0, 1.0)
            delta_u = next_u - self.prev_u

        t_before = float(self.now)
        n_before = len(self.samples)
        _, old_reward, ended, trunc, info = super().advance(np.zeros(3), fixed_weights=weights)
        self.prev_u = next_u

        rows = self.samples[n_before:]
        if np.isfinite(self.travel):
            step_dur = max(0.0, float(self.travel) - t_before)
        else:
            step_dur = float(len(rows) * DT)

        terms, diag = compute_reward_terms(
            rows,
            delta_u=delta_u,
            is_first_step=is_first_step,
            collision=(self.terminated_reason == "collision"),
            deadline=bool(trunc),
            step_duration=step_dur,
        )
        reward = float(sum(terms.values()))
        self.total_reward += reward - old_reward
        for k, val in terms.items():
            self.reward_sums[k] = self.reward_sums.get(k, 0.0) + val

        rec = self.cycle_records[-1]
        for k in list(rec):
            if k.startswith(("state[", "action[", "reward_")):
                del rec[k]
        rec.update({f"state[{i}]": float(val) for i, val in enumerate(obs_before)})
        rec.update({f"action[{i}]": float(val) for i, val in enumerate(next_u)})
        rec.update(
            reward=reward,
            **terms,
            **diag,
            phase=float(obs_before[9]),
        )

        if self.step_log_path is not None:
            if self.step_handle is None:
                self.step_handle = Path(self.step_log_path).open("w", encoding="utf-8-sig", newline="")
                self.step_writer = csv.DictWriter(self.step_handle, fieldnames=list(rec.keys()))
                self.step_writer.writeheader()
            self.step_writer.writerow(rec)

        if ended or trunc:
            info["episode_summary"] = self.metrics()
            if self.step_handle is not None:
                self.step_handle.flush()

        # Finite-horizon task with observed remaining time: terminal at collision or 30 s deadline
        return self.observe(), reward, bool(ended or trunc), False, info

    def metrics(self) -> dict:
        m = super().metrics()
        m["lc_start"] = float(self.start) if self.start is not None else np.nan
        m.update(self.reward_sums)
        return m

    def close(self):
        if self.step_handle is not None:
            self.step_handle.close()
            self.step_handle = None
        super().close()
