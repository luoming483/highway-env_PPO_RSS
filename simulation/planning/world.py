"""Paired two-lane numerical experiment with an independent causal IDM environment."""
from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from core import FsmConfig, LaneChangeFsm, Maneuver
from core.dynamics import propagate
from .model import (DT, HOME, LENGTH, STAY, TARGET, Car, Lateral, Motion, Scene, audit,
                    envelope, DEFAULT_ROAD)
from .planner import TrajectoryGame, evaluate, idm_accel

# During execution, check the locked path twice per second, before overlap.
STEP = DT


def initial(rv, gap, fv):
    return Scene(Car(0., 20.), Car(-gap-LENGTH, rv), Car(85., 25.), Car(45., fv))


def advance(car, acceleration, dt):
    x, v = propagate(car.s, car.v, acceleration, dt, 35.)
    return Car(x, v, acceleration)


def adjacent_action(scene, y, headway):
    """Only observed positions and speeds at this instant are available to the driver."""
    ego, adj, front, _ = scene
    base = idm_accel(adj, front, headway)
    if ego.s <= adj.s or ego.s >= front.s:
        return base
    visibility = min(1., max(0., (y-HOME)/(TARGET-HOME)*2))
    return base + visibility*(min(base, idm_accel(adj, ego, headway))-base)


@dataclass
class Execution:
    game: TrajectoryGame
    locked: Lateral | None = None

    def __post_init__(self):
        self.fsm = LaneChangeFsm(FsmConfig(preparation_time=1., execution_timeout=6.,
                                         minimum_confidence=0., minimum_improvement=0.))
        self.completed = False

    def step(self, scene, now, dt=1.):
        if self.locked is not None and now >= self.locked.start+self.locked.duration:
            if self.locked.target == HOME:
                self.locked = None
            else:
                self.completed = True
        decision, plans = self.game.plan(scene, now, self.locked)
        command = self.fsm.update(decision, dt, lane_change_complete=self.completed)
        if command.trigger is not None:
            self.locked = plans[command.trigger].path
        if command.abort:
            # A cancelled manoeuvre never jumps sideways. Verify a smooth return
            # before issuing it, and explicitly fail if neither path is feasible.
            path = self.locked.returning(now)
            options = [evaluate(scene, now, path, order, self.game.method, self.game.headway,
                                fitted=self.game.fitted)
                       for order in (-1, 1)]
            selected = min((p for p in options if p), key=lambda p: p.cost, default=None)
            if selected is not None:
                self.locked = path
        else:
            selected = plans.get(decision.maneuver if self.locked else Maneuver.KEEP)
        return decision, command, selected


def audit_inputs(rows, subdivisions=10):
    """Interpolate each execution interval, including the final fractional step.

    Hermite interpolation is exact for the constant-acceleration longitudinal
    segments and approximates the quintic lateral motion between samples.
    """
    data = np.asarray(rows)
    if len(data) > 1 and subdivisions > 1:
        t = data[:, 0]
        pos, vel = [1, 4, 6, 9, 11], [2, 5, 7, 10, 12]
        curve = CubicHermiteSpline(t, data[:, pos], data[:, vel])
        times = t[:-1, None] + np.diff(t)[:, None]*np.arange(subdivisions)/subdivisions
        points = np.r_[times.ravel(), t[-1]]
        data = np.zeros((len(points), len(FIELDS)))
        data[:, pos], data[:, vel] = curve(points), curve(points, 1)
    _, x, v, _, y, dy, rx, rv, _, fx, fv, cx, cv = data.T
    return (Motion(x, v), envelope(y, dy, v),
            [(Motion(rx, rv), TARGET), (Motion(fx, fv), TARGET), (Motion(cx, cv), HOME)])


def measure(rows, subdivisions=10):
    return audit(*audit_inputs(rows, subdivisions))


FIELDS = ("t", "x", "v", "a", "y", "dy", "adj_x", "adj_v", "adj_a", "front_x",
          "front_v", "current_x", "current_v")


def sample(t, scene, path):
    e, r, f, c = scene
    y, dy, _ = path.at(t)
    return (t, *e, y, dy, *r, f.s, f.v, c.s, c.v)


def run(scene, method, true_headway, *, game=None):
    runner = Execution(game or TrajectoryGame(method))
    rows = [sample(0., scene, STAY)]
    if runner.game.fitted:
        runner.game.fitted.observe(0., scene)
    events = []
    first = order = "none"
    start = None
    status = "timeout"
    now, cycle = 0., 1.
    while now < 30.:
        decision, cmd, plan = runner.step(scene, now, cycle)
        if now == 0.:
            first = decision.maneuver.name
        events.append(cmd.reason)
        if plan is None:
            status = "no_verified_path"
            break
        if cmd.trigger is not None:
            start = plan.path.start
        a = float(plan.u[0])
        cycle = .5 if runner.locked and not runner.completed else 1.
        for k in range(round(cycle/STEP)):
            t = now + k*STEP
            e, r, f, c = scene
            y = plan.path.at(t)[0]
            ra = adjacent_action(scene, y, true_headway)
            dt = STEP
            if advance(e, a, dt).s >= DEFAULT_ROAD:
                left = DEFAULT_ROAD-e.s
                dt = 2*left/(e.v+sqrt(max(0., e.v**2+2*a*left)))
                status = "finished"
            scene = Scene(advance(e, a, dt), advance(r, ra, dt), advance(f, 0., dt), advance(c, 0., dt))
            rows.append(sample(t+dt, scene, plan.path))
            if order == "none" and rows[-1][4] >= (HOME+TARGET)/2:
                order = "before" if scene.ego.s > scene.adjacent.s else "after"
            if runner.game.fitted and not runner.locked and (k+1) % round(.5/STEP) == 0:
                runner.game.fitted.observe(t+dt, scene)
            if status == "finished":
                break
        if status == "finished":
            break
        now += cycle
    check = measure(rows)
    last = rows[-1]
    return dict(method=method, status=status, first=first, order=order, start=start,
                completed=bool(abs(last[4]-TARGET) < 1e-6), time=last[0],
                max_headway_shift=runner.game.fitted.max_shift if runner.game.fitted else None,
                speed=DEFAULT_ROAD/last[0] if status == "finished" else None,
                gap=check.gap, ttc=check.ttc if np.isfinite(check.ttc) else None,
                safe=check.safe, collision=check.collision,
                aborts=events.count("target_lane_became_unsafe")+events.count("execution_timeout"),
                rear_min_accel=min(row[8] for row in rows),
                rear_braking=sum(min(0., b[8])**2*(b[0]-a[0]) for a, b in zip(rows, rows[1:]))), rows
