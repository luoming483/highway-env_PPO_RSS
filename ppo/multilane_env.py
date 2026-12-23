"""Gym interface. A policy can change three positive longitudinal cost weights only."""
import gymnasium as gym
import numpy as np

from core.fsm import LaneChangeState
from simulation.planning.multilane import (BASE, BRANCHES, CYCLE, DES, GAP, LENGTH, REGIMES,
                                    ROAD, TTC, Corridor, make_case, make_divergent_case, measure, nearby)

FEATURES = ["本车道 4 s 匀速外推净距相对 32 m 的差 / 16", "速度缺口 (28-v) / 6", "加速度 / 3", "最近冲击度 / 4",
            "车道序号 - 1", "状态机序号 / 3（保持、准备、执行、冷却）", "里程 / 960",
            "本车道前距 / 60", "本车与前车速度差 / 8", "前车加速度 / 2",
            "左道存在", "左前距 / 60", "本车与左前车速度差 / 8", "左后距 / 60",
            "左后车后验平均时距 / 2", "右道存在", "右前距 / 60", "右后距 / 60"]


def weights(action):
    raw = np.asarray(BASE)*np.exp2(1.5*np.clip(np.asarray(action, dtype=float), -1., 1.))
    return raw*(sum(BASE)/raw.sum(axis=-1, keepdims=True))


def rule(obs):
    deficit, gap, closing = obs[1], obs[7], obs[8]
    free = max(obs[10]*min(obs[11], obs[13]), obs[15]*min(obs[16], obs[17]))
    urge = np.clip(.6*deficit+.55*(gap-.7)-.9*closing+.25*free, -1., 1.)
    return np.array([urge, -.6*urge, -urge])


class MultiLaneWeightEnv(gym.Env):
    observation_space = gym.spaces.Box(-2., 2., shape=(18,), dtype=np.float32)
    action_space = gym.spaces.Box(-1., 1., shape=(3,), dtype=np.float32)

    def __init__(self, *, estimator=None):
        super().__init__()
        self.estimator = estimator

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        case = options.get("case")
        if case is None:
            key = int(self.np_random.integers(100000, 100000000))
            if seed is not None or not getattr(self, "_deck", None):
                self._deck = list(self.np_random.permutation(REGIMES + BRANCHES))
            mode = str(self._deck.pop())
            case = make_case(mode, key) if mode in REGIMES else make_divergent_case(key, mode)
        self.world = Corridor(case, options.get("mobil", False), estimator=self.estimator,
                              log=options.get("log"))
        self.last = np.zeros(3)
        self.actions = []
        self.total = 0.
        return self.obs(), {}

    def obs(self):
        w = self.world
        e = w.ego

        def lane(i):
            f, r = nearby(w.cars, i, e.s)
            return [(f.car.s-e.s-LENGTH)/60 if f else 2.,
                    (e.v-f.car.v)/8 if f else 0., f.car.a/2 if f else 0.,
                    (e.s-r.car.s-LENGTH)/60 if r else 2.,
                    w.game.models[r.vid].belief.mean/2 if r else 0.]

        front = lane(w.idx)
        left, right = lane(w.idx+1), lane(w.idx-1)
        projected_gap = 60*front[0]-32*front[1]
        values = [(projected_gap-32.)/16., (DES-e.v)/6, e.a/3, w.jerk/4, w.idx-1,
                  list(LaneChangeState).index(w.fsm.state)/3, e.s/ROAD, *front[:3],
                  float(w.idx < 2), *left[:2], *left[3:], float(w.idx > 0), right[0], right[3]]
        return np.clip(np.array(values, dtype=np.float32), -2., 2.)

    def step(self, action):
        u = np.clip(np.asarray(action, dtype=float), -1., 1.)
        if u.shape != (3,) or not np.isfinite(u).all():
            raise ValueError("Expected three finite log multipliers")
        w = self.world
        self.actions.append(u)
        start = len(w.trace)
        reward = -.005*float((u-self.last)@(u-self.last))
        self.last = u
        for _ in range(2):
            v = w.ego.v
            w.cycle(weights(u))
            dt = w.trace[-1][1]
            a, j = w.ego.a, w.jerk
            reward += dt*((v+.5*a*dt-DES)/4. - .65*j*j - .045*a*a)
            reward += .35*(w.ego.v-v)
            if w.done:
                break
        check = measure(w.trace[start:], 1)
        reward -= (w.now-w.trace[start][0])*(.4*max(0., 8-check.gap)**2+max(0., 3.2-check.ttc)**2)
        self.total += reward
        finished = w.ego.s >= ROAD-1e-7
        info = dict(regime=w.case.branch or w.case.regime, **self.metrics()) if w.done else {}
        return self.obs(), float(reward), finished, w.done and not finished, info

    def metrics(self):
        w = self.world
        trace = np.asarray(w.trace)
        a, dt = trace[:, 4], trace[:, 1]
        j = np.diff(a, prepend=0.)/CYCLE
        check = measure(trace, 1)
        return dict(completion=int(w.ego.s >= ROAD-1e-7), collisions=int(check.collision),
                    gap_violations=int(check.gap < GAP), ttc_violations=int(check.ttc < TTC),
                    min_gap=check.gap, min_ttc=check.ttc, mean_speed=w.ego.s/w.now, travel_time=w.now,
                    jerk_rms=np.sqrt(dt@(j*j)/w.now), accel_rms=np.sqrt(dt@(a*a)/w.now),
                    lane_changes=w.changes, aborts=w.aborts, fallbacks=w.fallbacks, reward=self.total)
