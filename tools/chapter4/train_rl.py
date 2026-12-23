"""Development-only selection, then three independent, final-policy-only PPO runs."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from time import perf_counter

from tools.chapter4.common import (DATA, DEV, GRID, OUT, SEEDS, STEPS, OURS, MultiLaneWeightEnv,
                           grid_job, product, rollout, np)
from ppo.multilane_env import weights


def benchmark(*, estimator=None):
    env = MultiLaneWeightEnv(estimator=estimator)
    env.reset(seed=900)
    t = perf_counter()
    for _ in range(200):
        _, _, done, timeout, _ = env.step(np.zeros(3))
        if done or timeout:
            env.reset()
    value = (perf_counter()-t)*5
    print(f"200 environment steps: {value:.3f} ms/step", flush=True)
    return value


def development(*, estimator=None, out=OUT, workers=12):
    import pandas as pd
    evaluate = partial(grid_job, estimator=estimator)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for row, _ in pool.map(evaluate, product(["dev"], DEV, range(-1, len(GRID))))]
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"data"/"development.csv", index=False)
    scores = frame.groupby("grid").mean(numeric_only=True)
    print(scores[["completion", "mean_speed", "jerk_rms", "reward"]].to_string(), flush=True)
    safe = scores.query("grid >= 0 and completion == 1 and collisions + gap_violations + ttc_violations == 0")
    return int(safe.reward.idxmax())


def train(key, *, estimator=None, out=OUT, steps=STEPS):
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from ppo.stage2_policy import CrossFitBuffer, SquashedPolicy, learning_rate
    from simulation.planning.multilane import LENGTH, REGIMES, BRANCHES
    data = out/"data"
    make_env = partial(MultiLaneWeightEnv, estimator=estimator)

    class History(BaseCallback):
        def __init__(self):
            super().__init__()
            self.curves, self.episodes, self.dev, self.probes = [], [], [], []
            # The first full deck actually used by worker zero, reconstructed
            # with an independent RNG to avoid perturbing training.
            env = make_env()
            self.panel = []
            for i in range(len(REGIMES + BRANCHES)):
                env.reset(seed=key if i == 0 else None)
                self.panel.append(env.world.case)

        def _on_step(self):
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    self.episodes.append({k: info[k] for k in ("regime", "reward", "mean_speed", "jerk_rms")})
            return True

        def _on_rollout_end(self):
            episodes = pd.DataFrame(self.episodes)
            counts = episodes.regime.value_counts().to_dict()
            assert set(counts) == set(REGIMES + BRANCHES)
            balanced = episodes.groupby("regime").mean().mean()
            self.episodes.clear()
            self.curves.append(dict(steps=self.num_timesteps, raw_reward=episodes.reward.mean(), **balanced, **counts))
            pd.DataFrame(self.curves).to_csv(data/f"curve_{key}.csv", index=False)
            if self.num_timesteps % 8192 == 0:
                print(key, self.curves[-1], flush=True)

        def validate(self):
            self.model.policy.set_training_mode(False)
            for case in self.panel:
                probe = make_env()
                obs, _ = probe.reset(options={"case": case})
                while not probe.world.done:
                    obs, *_, result = probe.step(self.model.predict(obs, deterministic=True)[0])
                self.probes.append(dict(steps=self.num_timesteps, **result))
            pd.DataFrame(self.probes).to_csv(data/f"panel_{key}.csv", index=False)
            for scenario in DEV:
                result, trace, actions = rollout("dev", scenario, OURS,
                                                  lambda obs: self.model.predict(obs, deterministic=True)[0],
                                                  estimator=estimator)
                # Record modulation on independently defined traffic windows.
                free, constrained = [], []
                for row, u in zip(trace[::2], actions):
                    leaders = [(row[i+1]-row[2]-LENGTH, row[i+2], row[i+3]) for i in range(11, len(row), 4)
                               if row[i] == row[7] and row[i+1] > row[2]]
                    gap, v, a = min(leaders, default=(999., 28., 0.))
                    if gap < 32.+3*(row[3]-v) or a < -.5:
                        constrained.append(u)
                    elif row[3] < 27.:
                        free.append(u)
                modulation = {}
                for group, values in (("free", free), ("blocked", constrained)):
                    if values:
                        modulation.update(zip((group+"_"+s for s in "vaj"), np.mean(weights(values), axis=0)))
                self.dev.append(dict(steps=self.num_timesteps, regime=scenario[0], key=scenario[1],
                                     **result, **modulation))
            pd.DataFrame(self.dev).to_csv(data/f"dev_{key}.csv", index=False)

        def _on_rollout_start(self):
            if self.num_timesteps % 8192 == 0:
                self.validate()

        def _on_training_end(self):
            self.validate()

    env = SubprocVecEnv([make_env]*4, start_method="spawn")
    try:
        model = PPO(SquashedPolicy, env, seed=key, device="cpu", n_steps=1024, batch_size=256,
                    n_epochs=10, learning_rate=learning_rate, gamma=.96, gae_lambda=.55, ent_coef=.002,
                    vf_coef=.05, rollout_buffer_class=CrossFitBuffer,
                    policy_kwargs=dict(net_arch=[64, 64], activation_fn=torch.nn.Tanh, log_std_init=-.6))
        model.learn(total_timesteps=steps, callback=History())
        model.save(out/"models"/f"ppo_{key}")
        print("Saved final policy", key, model.num_timesteps, flush=True)
        return model.num_timesteps
    finally:
        env.close()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    (OUT/"models").mkdir(exist_ok=True, parents=True)
    ms = benchmark()
    optimum = development()
    print("Dev optimum", optimum, GRID[optimum], flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        trained = list(pool.map(train, SEEDS))
    assert trained == [STEPS]*3
    config = dict(ms_per_step=ms, static_index=optimum, static_action=GRID[optimum],
                  no_seed_selection=True, no_checkpoint_selection=True, seeds=SEEDS, steps=trained)
    (DATA/"training.json").write_text(json.dumps(config, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
