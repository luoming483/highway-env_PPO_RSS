"""Shared experiment definitions. All evaluation starts from the same reset protocol."""
import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

from itertools import product
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ppo.multilane_env import MultiLaneWeightEnv, rule
from simulation.planning.multilane import REGIMES, BRANCHES, make_case, make_divergent_case

OUT = ROOT/"runs/chapter4"
DATA = OUT/"data"
SEEDS = (0, 1, 2)
STEPS = 65536
GRID = list(product((-1., 0., 1.), repeat=3))
DEV = list(product(REGIMES, range(4100, 4108)))
C0, F, RULE, FROZEN, OURS, MOBIL = METHODS = (
    "C0", "F", "Rule_Sched", "Afreeze", "Ours_PPO_Weight", "IDM_MOBIL")
SUITES = {"nominal": list(product(REGIMES, range(5100, 5130))),
          "shift": list(product(REGIMES, range(6100, 6120))),
          "divergent": list(product(BRANCHES, range(7100, 7130)))}


def rollout(suite, scenario, method, policy=None, *, estimator=None, log=None):
    regime, key = scenario
    case = (make_divergent_case(key, regime) if regime in BRANCHES else
            make_case(regime, key, suite == "shift"))
    env = MultiLaneWeightEnv(estimator=estimator)
    obs, _ = env.reset(options=dict(case=case, mobil=method == MOBIL, log=log))
    action = np.zeros(3)
    if method == FROZEN:
        action = policy(obs)
    elif method == F:
        action = policy
    while True:
        if method == OURS:
            action = policy(obs)
        elif method == RULE:
            action = rule(obs)
        obs, _, finished, timeout, result = env.step(action)
        if finished or timeout:
            result.pop("regime")
            return result, np.asarray(env.world.trace), np.asarray(env.actions)


def grid_job(job, *, estimator=None):
    suite, scenario, index = job
    method = F if index >= 0 else RULE
    stats, trace, _ = rollout(suite, scenario, method, GRID[index], estimator=estimator)
    return dict(suite=suite, regime=scenario[0], key=scenario[1], grid=index, **stats), trace
