"""Plant-side interventions for paired Chapter 3 experiments."""
from collections import deque
from dataclasses import dataclass, field
import math
import random

import numpy as np

from .highway import driver, warmup
from .model import DT, LENGTH, Car, Scene


def linear_following(car, leader, headway, free_speed):
    """Constant time gap feedback with relative-speed damping and a cruise limit."""
    gap_error = leader.s - car.s - LENGTH - 2. - car.v * headway
    following = .18 * gap_error + .5 * (leader.v - car.v)
    cruise = .6 * (free_speed - car.v)
    return max(-5., min(1.5, following, cruise))


@dataclass(frozen=True)
class Conditions:
    linear_history: bool = False
    linear_execution: bool = False
    signal: float | None = None
    noise: bool = False
    delay: float = 0.
    filtered: bool = False
    fast_sampling: bool = False
    lead_brake: bool = False

    def __post_init__(self):
        if self.filtered and not self.noise:
            raise ValueError("Filter experiments require noisy measurements")
        if self.fast_sampling and not self.filtered:
            raise ValueError("Intermediate measurements require a causal filter")
        if self.signal not in (None, 0., 1.):
            raise ValueError("Use the original, absent, or full advance signal response")
        if not 0 <= self.delay <= .5 or not math.isclose(round(self.delay/DT)*DT, self.delay):
            raise ValueError("Delay must be a multiple of DT in [0, 0.5]")


CONDITIONS = {
    "reference": Conditions(),
    "linear": Conditions(linear_history=True, linear_execution=True),
    "linear_history": Conditions(linear_history=True),
    "linear_execution": Conditions(linear_execution=True),
    "signal_off": Conditions(signal=0.),
    "signal_on": Conditions(signal=1.),
    "noise": Conditions(noise=True),
    "delay": Conditions(delay=.2),
    "noise_delay": Conditions(noise=True, delay=.2),
    "filtered": Conditions(noise=True, filtered=True),
    "filtered_delay": Conditions(noise=True, delay=.2, filtered=True),
    "filtered_20hz": Conditions(noise=True, filtered=True, fast_sampling=True),
    "filtered_20hz_delay": Conditions(noise=True, delay=.2, filtered=True, fast_sampling=True),
}


class KinematicFilter:
    """Causal [position, speed] Kalman filter. No truth acceleration in prediction."""
    covariance = np.diag([.5**2, .3**2])

    def __init__(self):
        self.time = None

    def step(self, t, car):
        z = np.array([car.s, car.v])
        if self.time is None:
            self.state, self.P = z, self.covariance.copy()
        else:
            dt = t-self.time
            if dt <= 0:
                raise ValueError("Observations must have increasing timestamps")
            F = np.array([[1., dt], [0., 1.]])
            g = np.array([dt**2/2, dt])
            prediction = F @ self.state
            # Keep velocity process variance per second fixed at the 2 Hz value.
            P = F @ self.P @ F.T + .7**2 * (.5/dt) * np.outer(g, g)
            gain = np.linalg.solve(P+self.covariance, P).T
            self.state = prediction + gain @ (z-prediction)
            self.P = P - gain @ P
        self.time = t
        return Car(float(self.state[0]), max(0., float(self.state[1])), car.a)


@dataclass
class Trial:
    seed: int
    config: Conditions
    cruise: float
    pending: deque = field(init=False)

    def __post_init__(self):
        self.pending = deque([0.] * round(self.config.delay/DT))
        self.filters = [KinematicFilter() for _ in range(3)] if self.config.filtered else []

    def history(self, args):
        if self.config.linear_history:
            return warmup(*args, following=linear_following, free_speed=self.cruise)
        return warmup(*args)

    def observe(self, t, scene):
        if not self.config.noise:
            return scene
        # Pair methods on the same clock, independent of control flow / prior draws.
        tick = round(t/DT)
        key = (1000*self.seed + round(2*t) if tick % 10 == 0 else
               10**10 + 1000*self.seed + tick)
        rng = random.Random(key)

        def measured(c):
            return Car(c.s + rng.gauss(0., .5), max(0., c.v + rng.gauss(0., .3)), c.a)

        others = [measured(c) for c in scene[1:]]
        if self.filters:
            others = [tracker.step(t, car) for tracker, car in zip(self.filters, others)]
        return Scene(scene.ego, *others)

    def rear(self, scene, y, age, style, free):
        # Endpoints of attention() switch the advance cue only. Intrusion response stays on.
        cue = None if self.config.signal is None else (.7 if not self.config.signal else 1.3)
        if self.config.linear_execution:
            return driver(scene, y, age, style, self.cruise, signal_style=cue, following=linear_following)
        return driver(scene, y, age, style, free, signal_style=cue)

    def actuate(self, command):
        self.pending.append(command)
        return self.pending.popleft()

    def current_action(self, t):
        # A mild one-second speed loss unseen by the constant-speed predictor.
        return -1. if self.config.lead_brake and 1.5 <= t < 2.5 else 0.
