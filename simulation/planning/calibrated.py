"""Map observed histories and candidate cut-ins to delayed, bounded response paths."""
from collections import deque
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from core.behavior import Belief, Following, infer
from core.cutin import HORIZON, ResponseFit
from core.headway import INTERVAL, WINDOW, HeadwayModel
from .model import DT, LENGTH, T, Motion
from .response import Response

FITTED = ("continuous", "prior", "ridge")
LOCAL_CALIBRATION = Path(__file__).resolve().parents[2] / "runs/chapter2/data/cutin.json"
FROZEN_CALIBRATION = Path(__file__).with_name("us101_calibration.json")


@lru_cache(maxsize=1)
def calibration():
    """Prefer local Chapter 2 results. Never mask an invalid local fit."""
    try:
        source = LOCAL_CALIBRATION.read_text(encoding="utf8")
    except FileNotFoundError:
        source = FROZEN_CALIBRATION.read_text(encoding="utf8")
    data = json.loads(source)
    return {k: data[k] for k in ("prior", "sigma", "ridge", "fit")}


def response_path(car, onset, delay, command):
    duration = HORIZON - delay
    a = np.clip(command, -min(4., car.v/duration), min(2., (35.-car.v)/duration))
    elapsed = np.maximum(0., T-onset-delay)
    age = np.minimum(duration, elapsed)
    v = car.v + a*age
    x = car.s + car.v*T + a*age*(elapsed-.5*age)
    return Response(Motion(x, v), np.diff(v)/DT, 0.)


class Calibrated:
    """Per-episode estimator. Never receives a driver's latent IDM parameter."""

    def __init__(self, method, calibration, *, estimator: HeadwayModel | None = None):
        self.method = method
        self.estimator = estimator
        self.prior = (estimator.prior if estimator is not None else
                      Belief(**{k: tuple(v) for k, v in calibration["prior"].items()}))
        self.belief = self.prior
        self.fit = ResponseFit(**calibration["fit"])
        self.sigma = estimator.sigma if estimator is not None else calibration["sigma"]
        self.ridge = np.asarray(calibration["ridge"])
        self.free_speeds = None
        self.history = deque(maxlen=WINDOW+1 if estimator is not None else 11)
        self.max_shift = 0.
        self.acceleration = 0.

    def observe(self, t, scene):
        car, front = scene.adjacent, scene.front
        gap = front.s-car.s-LENGTH
        if gap <= 0 or gap > 120:
            self.history.clear()
            self.belief, self.acceleration = self.prior, 0.
            return
        interval = INTERVAL if self.estimator is not None else .5
        if self.history and abs(t-self.history[-1][0]-interval) > 1e-6:
            self.history.clear()
        self.history.append((t, Following(car.v, front.v, gap)))
        states = [s for _, s in self.history]
        pairs = []
        for a, b in zip(states, states[1:]):
            # During the Chapter 3 speed dip the measurement is an interval
            # mean. Approximate its IDM input at the observed midpoint.
            state = a if self.estimator is not None or self.free_speeds is None else Following(
                (a.speed+b.speed)/2, (a.lead_speed+b.lead_speed)/2, (a.gap+b.gap)/2)
            pairs.append((state, (b.speed-a.speed)/interval))
        if self.method != "prior":
            if self.estimator is None:
                self.belief = infer(pairs, self.prior, self.sigma, free_speeds=self.free_speeds)
            else:
                self.belief = self.estimator.estimate(pairs)
            self.max_shift = max(self.max_shift, abs(self.belief.mean-self.prior.mean))
        self.acceleration = float(np.mean([a for _, a in pairs[-3:]])) if pairs else 0.

    def responses(self, car, ego, crossing):
        # At the proposed crossing read only the ego candidate and a coasting
        # extrapolation of the neighbour. Recompute after every QP update.
        k = int(np.clip(round(crossing/DT), 0, len(T)-1))
        gap = ego.x[k] - car.s - car.v*T[k] - LENGTH
        state = Following(car.v, max(0., ego.v[k]), max(.01, gap))
        if self.method == "ridge":
            features = [1., car.v/25., (state.lead_speed-car.v)/5., state.gap/25.,
                        self.belief.mean, self.acceleration]
            # The regressor estimates a 1.6 s speed change, not an acceleration.
            return [(1., response_path(car, T[k], 0., self.ridge @ features / HORIZON))]
        end = min(len(T)-1, k + round(HORIZON/DT))
        lead_a = (ego.v[end]-ego.v[k]) / HORIZON
        return [(p, response_path(car, T[k], self.fit.delay,
                                  self.fit.command(state, h, self.acceleration, lead_a)))
                for h, p in self.belief.items() if p > 0]
