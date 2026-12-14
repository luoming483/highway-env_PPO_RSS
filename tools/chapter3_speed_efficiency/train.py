"""Single-shot 3-seed lightweight [64, 64] PPO training for Chapter 3 speed & efficiency."""
import os

for _k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[_k] = "1"

import csv
import hashlib
import json
import platform
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import SubprocVecEnv

from environment import SpeedEfficiencyEnv, base, physics
from settings import CONFIG, OUT, prepare


class SquashedPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        self.action_dist = SquashedDiagGaussianDistribution(self.action_space.shape[0])
        super()._build(lr_schedule)


class LoggedPPO(PPO):
    def train(self):
        super().train()
        row = dict(
            step=self.num_timesteps,
            **{
                k: float(v)
                for k, v in self.logger.name_to_value.items()
                if k.startswith("train/") and np.isscalar(v)
            },
        )
        p = Path(self.loss_path)
        is_new = not p.exists()
        with p.open("a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if is_new:
                w.writeheader()
            w.writerow(row)


class DevCallback(BaseCallback):
    def __init__(self, seed: int):
        super().__init__()
        self.seed = seed
        self.rows = []
        self.val_rows = []
        self.last_log = 0
        self.t0 = time.perf_counter()

    def run_dev_eval(self, phase_label: str):
        env = SpeedEfficiencyEnv(training=False)
        try:
            for sc in CONFIG["scenarios"]:
                for case in CONFIG["development_seeds"]:
                    obs, _ = env.reset(options=dict(scenario=sc, case_seed=case))
                    while True:
                        act, _ = self.model.predict(obs, deterministic=True)
                        obs, _, done, _, _ = env.step(act)
                        if done:
                            break
                    self.val_rows.append(
                        env.metrics()
                        | dict(step=self.num_timesteps, seed=self.seed, checkpoint_phase=phase_label)
                    )
        finally:
            env.close()
        base.write_csv(OUT / "data" / f"validation_seed{self.seed}.csv", self.val_rows)

    def _on_training_start(self):
        self.run_dev_eval("before_update")

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode_summary" in info:
                self.rows.append(info["episode_summary"] | dict(step=self.num_timesteps, seed=self.seed))
        if self.num_timesteps - self.last_log >= 4096 and self.rows:
            self.last_log = self.num_timesteps
            base.write_csv(OUT / "data" / f"train_curve_seed{self.seed}.csv", self.rows)
            recent = self.rows[-50:]
            print(
                f"seed={self.seed} step={self.num_timesteps} ep={len(self.rows)} "
                f"ret50={np.mean([r['episode_return'] for r in recent]):.4f} "
                f"v50={np.mean([r['mean_speed'] for r in recent]):.3f} "
                f"elapsed={time.perf_counter() - self.t0:.1f}s",
                flush=True,
            )
        if self.num_timesteps % 16384 == 0:
            self.model.save(OUT / "data" / f"checkpoint_seed{self.seed}_step{self.num_timesteps}")
            self.run_dev_eval("before_rollout_update")
        return True

    def _on_training_end(self):
        if self.rows:
            base.write_csv(OUT / "data" / f"train_curve_seed{self.seed}.csv", self.rows)
        self.run_dev_eval("final_after_update")


def make_worker(seed: int, rank: int):
    def _init():
        return SpeedEfficiencyEnv(
            train_seed=seed,
            rank=rank,
            log_path=OUT / "logs" / f"steps_seed{seed}_worker{rank}.csv",
        )

    return _init


def train_one_seed(seed: int) -> dict:
    torch.set_num_threads(1)
    meta_path = OUT / "data" / f"policy_seed{seed}.json"
    attempt_path = OUT / "logs" / f"attempt_seed{seed}.json"
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8"))["status"] == "complete":
        return json.loads(meta_path.read_text(encoding="utf-8"))
    if attempt_path.exists():
        raise RuntimeError(f"Seed {seed} already attempted; refusing silent restart.")
    attempt_path.write_text(
        json.dumps(dict(seed=seed, started=time.time(), budget=CONFIG["total_timesteps"])),
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    env = None
    try:
        env = SubprocVecEnv([make_worker(seed, r) for r in range(CONFIG["n_envs"])], start_method="spawn")
        arch = CONFIG["net_arch"]
        model = LoggedPPO(
            SquashedPolicy,
            env,
            seed=seed,
            verbose=0,
            learning_rate=CONFIG["learning_rate"],
            n_steps=CONFIG["n_steps"],
            batch_size=CONFIG["batch_size"],
            n_epochs=CONFIG["n_epochs"],
            gamma=CONFIG["gamma"],
            gae_lambda=CONFIG["gae_lambda"],
            clip_range=CONFIG["clip_range"],
            ent_coef=CONFIG["ent_coef"],
            policy_kwargs=dict(
                net_arch=dict(pi=list(arch), vf=list(arch)),
                activation_fn=torch.nn.Tanh,
            ),
            device="cpu",
        )
        model.loss_path = str(OUT / "data" / f"ppo_losses_seed{seed}.csv")
        cb = DevCallback(seed)
        model.learn(total_timesteps=CONFIG["total_timesteps"], callback=cb)
        model.save(OUT / "data" / f"policy_seed{seed}")
        torch.save(model.policy.state_dict(), OUT / "data" / f"policy_seed{seed}.pt")
        res = dict(
            seed=seed,
            status="complete",
            timesteps=int(model.num_timesteps),
            episodes=len(cb.rows),
            elapsed_seconds=round(time.perf_counter() - t0, 2),
        )
    except Exception:
        res = dict(
            seed=seed,
            status="failed",
            elapsed_seconds=round(time.perf_counter() - t0, 2),
            error=traceback.format_exc(),
        )
        print(res["error"], flush=True)
    finally:
        if env is not None:
            env.close()

    meta_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res), flush=True)
    return res


def freeze_experiment():
    prepare()
    cfg_path = OUT / "config" / "experiment.json"
    if cfg_path.exists():
        assert json.loads(cfg_path.read_text(encoding="utf-8")) == CONFIG, "Registered CONFIG mutated!"
    else:
        cfg_path.write_text(json.dumps(CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")

    here = Path(__file__).resolve().parent
    tracked = [
        *(here / name for name in ["settings.py", "environment.py", "check_environment.py", "train.py"]),
        Path(base.__file__),
        Path(physics.__file__),
    ]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked}
    (OUT / "config" / "training_source_hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    hw = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        logical_cpus=os.cpu_count(),
        torch=torch.__version__,
        cuda=torch.cuda.is_available(),
        net_arch=CONFIG["net_arch"],
    )
    (OUT / "config" / "hardware.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
    for p in here.glob("*.py"):
        shutil.copy2(p, OUT / "src" / p.name)


def main():
    freeze_experiment()
    print("=== Starting 3-seed lightweight [64, 64] PPO training ===", flush=True)
    with ProcessPoolExecutor(max_workers=len(CONFIG["train_seeds"])) as pool:
        results = list(pool.map(train_one_seed, CONFIG["train_seeds"]))
    (OUT / "logs" / "training_status.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    assert all(r["status"] == "complete" for r in results), "One or more seeds failed; logs preserved."
    print("ALL_SEEDS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
