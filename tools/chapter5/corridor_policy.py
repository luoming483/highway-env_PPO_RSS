"""Transfer the Chapter 4 longitudinal weights to the four-car experiment.

Create one CorridorPolicy per episode. SB3 actors are cached per process by the
Chapter 4 loader. There is no simulator step, steering command or lane choice
in this adapter.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from core.fsm import LaneChangeState
from core.headway import SHARED
from ppo.multilane_env import MultiLaneWeightEnv, weights
from simulation.planning.multilane import nearby
from tools.chapter4.bridge import policy_config
from tools.chapter4.common import GRID, OUT, SEEDS
from tools.chapter4.run_eval import actor


MODES = ("base", "fixed", "frozen", "online")


def observation(measured, belief, lane_index, state, jerk, *, prior=SHARED.prior):
    """Encode a measured, two-lane snapshot using the original 18 features.

    The vehicle called adjacent in Chapter 3 may already have passed the ego.
    Its posterior follows its identity, never the left-rear slot. When a
    different car occupies that slot, no observations of its style are available.
    """
    if lane_index not in (0, 1) or not isinstance(state, LaneChangeState):
        raise ValueError("Expected a two-lane index and the current FSM state")
    if not np.isfinite(measured).all() or not np.isfinite(jerk):
        raise ValueError("Expected finite measured states and jerk")
    if belief.headways != prior.headways:
        raise ValueError("Prior and posterior use different grids")
    cars = [SimpleNamespace(vid=name, idx=idx, car=getattr(measured, name))
            for name, idx in (("current", 0), ("adjacent", 1), ("front", 1))]
    models = {c.vid: SimpleNamespace(belief=belief if c.vid == "adjacent" else prior)
              for c in cars}
    _, rear = nearby(cars, lane_index+1, measured.ego.s)
    # Use exactly the training-side gap normalizers, mileage / 960, feature
    # order, clipping and dtype. No car has access to a fictitious third lane.
    env = MultiLaneWeightEnv()
    env.world = SimpleNamespace(ego=measured.ego, cars=cars, idx=lane_index, jerk=jerk,
                                fsm=SimpleNamespace(state=state), game=SimpleNamespace(models=models))
    obs = env.obs()
    obs[10] = float(lane_index == 0)
    return obs, rear.vid if rear is not None else None


class CorridorPolicy:
    """One-second speed, acceleration and jerk weighting callback for highway.run."""

    def __init__(self, mode, learner=0, *, estimator=None, prior=None, root=OUT):
        if mode not in MODES:
            raise ValueError(f"Unknown Chapter 4 cost policy: {mode}")
        if estimator is not None and prior is not None and prior != estimator.prior:
            raise ValueError("Inconsistent estimator and prior")
        self.prior = estimator.prior if estimator is not None else prior or SHARED.prior
        self.mode = mode
        self.learner = learner if mode in ("frozen", "online") else -1
        self.records = []
        self._action = np.zeros(3)
        self._policy = None
        if mode == "base":
            return
        root = Path(root).resolve()
        if root != OUT and estimator is None:
            raise ValueError("Supply the locked estimator for six-point retraining")
        config = policy_config(root, estimator)
        if mode == "fixed":
            self._action = np.asarray(GRID[config["static_index"]])
        else:
            if learner not in SEEDS:
                raise ValueError(f"Invalid PPO learner: {learner}")
            self._policy = actor(learner, root)

    def __call__(self, measured, belief, lane_index, state, jerk, now):
        if now != len(self.records):
            raise ValueError("Expected a new episode at t=0 and one weight update each second")
        obs, rear = observation(measured, belief, lane_index, state, jerk, prior=self.prior)
        infer = self.mode == "online" or (self.mode == "frozen" and not self.records)
        if infer:
            self._action = np.asarray(self._policy(obs), dtype=float)
        if (self._action.shape != (3,) or not np.isfinite(self._action).all()
                or (np.abs(self._action) > 1.).any()):
            raise ValueError("Expected three bounded longitudinal PPO outputs")
        cost = weights(self._action)
        # Log the observations at every callback, including frozen controls.
        # inferred distinguishes fresh network output from an action held fixed.
        self.records.append(dict(t=float(now), lane=int(lane_index), state=state.value,
                                 obs=obs.tolist(), action=self._action.tolist(), weights=cost.tolist(),
                                 mode=self.mode, learner=self.learner, inferred=infer,
                                 left_rear=rear, posterior_used=rear == "adjacent"))
        return tuple(map(float, cost))
