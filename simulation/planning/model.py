"""SI units, road-aligned neighbours and a rotating rectangular ego vehicle."""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from simulation.geometry import LENGTH, WIDTH, rectangle_overlap

HORIZON_S = 8.0
LANE_CHANGE_DURATION = 3.0
GAP = 5.0
TTC = 2.0
DEFAULT_DES = 25.0
DEFAULT_ROAD = 200.0
START_TIMES = (0., .5, 1., 1.5, 2.)
DT = .05
T = np.arange(round(HORIZON_S/DT)+1) * DT
HOME, TARGET = 1.75, 5.25
N = len(T) - 1
# Four two-second constant-acceleration intervals. Integrate exactly on the grid.
B = np.repeat(np.eye(4), N // 4, axis=0)
V = np.vstack([np.zeros(4), np.cumsum(B * DT, axis=0)])
S = np.vstack([np.zeros(4), np.cumsum(V[:-1] * DT + .5 * B * DT**2, axis=0)])


class Car(NamedTuple):
    s: float
    v: float
    a: float = 0.


class Scene(NamedTuple):
    ego: Car
    adjacent: Car
    front: Car
    current: Car


class Motion(NamedTuple):
    x: np.ndarray
    v: np.ndarray


def motion(car, u):
    return Motion(car.s + car.v*T + S @ u, car.v + V @ u)


def coast(car):
    return Motion(car.s + car.v*T, np.full_like(T, car.v))


@dataclass(frozen=True)
class Lateral:
    start: float
    target: float = TARGET
    y: float = HOME
    vy: float = 0.
    ay: float = 0.
    duration: float = LANE_CHANGE_DURATION

    def at(self, t):
        # Match position, velocity and acceleration even when reversing a manoeuvre.
        h = self.duration
        z = np.clip((t - self.start)/h, 0., 1.)
        delta, b, c = self.target - self.y, self.vy*h, .5*self.ay*h*h
        d, e, f = 10*delta-6*b-3*c, -15*delta+8*b+3*c, 6*delta-3*b-c
        y = self.y + z*(b + z*(c + z*(d + z*(e + z*f))))
        dy = (b + z*(2*c + z*(3*d + z*(4*e + z*5*f))))/h
        ddy = (2*c + z*(6*d + z*(12*e + z*20*f)))/h**2
        return y, dy, ddy

    def returning(self, now):
        y, vy, ay = self.at(now)
        return Lateral(now, HOME, y, vy, ay)


STAY = Lateral(0., HOME)
SETTLED = Lateral(0., TARGET, TARGET)


class Envelope(NamedTuple):
    y: np.ndarray
    heading: np.ndarray
    dx: np.ndarray
    dy: np.ndarray

    def active(self, lane):
        return np.abs(self.y - lane) <= self.dy

    def bracket(self, lane):
        """Enforce both ends of the step containing entry into or exit from overlap."""
        active = self.active(lane)
        return active | np.r_[False, active[:-1]] | np.r_[active[1:], False]


def envelope(y, lateral_speed, speed):
    heading = np.arctan2(lateral_speed, np.maximum(speed, 1e-9))
    c, s = np.abs(np.cos(heading)), np.abs(np.sin(heading))
    return Envelope(y, heading, (LENGTH*(1+c) + WIDTH*s)/2, (WIDTH*(1+c) + LENGTH*s)/2)


def clearance(ego, other, box):
    # Roles follow longitudinal order at each instant, including after a pass.
    delta = other.x - ego.x
    return np.abs(delta) - box.dx, np.where(delta >= 0, ego.v-other.v, other.v-ego.v)


class Audit(NamedTuple):
    gap: float
    ttc: float
    collision: bool

    @property
    def safe(self):
        return not self.collision and self.gap >= GAP and self.ttc >= TTC


def audit(ego, box, neighbours):
    g_min = t_min = np.inf
    collision = False
    for other, lane in neighbours:
        active = box.active(lane)
        gap, closing = clearance(ego, other, box)
        if np.any(active):
            g_min = min(g_min, float(np.min(gap[active])))
            approaching = active & (closing > 1e-9)
            if np.any(approaching):
                t_min = min(t_min, float(np.min(gap[approaching] / closing[approaching])))
        collision |= bool(rectangle_overlap(ego.x, box.y, box.heading, other.x, lane).any())
    return Audit(g_min, t_min, collision)
