"""Chapter 4. Causal, three-lane, receding-horizon corridor experiment (SI)."""
from dataclasses import dataclass, field, replace
from math import pi, sin, sqrt
from random import Random

import numpy as np
from scipy.optimize import minimize

from core import FsmConfig, LaneChangeFsm, Maneuver
from core.behavior import Belief, Following, credible_belief, group_headways
from core.fsm import LaneChangeState
from core.game import StackelbergLaneChange
from core.headway import HeadwayModel
from core.types import CandidateScore
from .calibrated import Calibrated, calibration
from .model import (DT, GAP, LENGTH, S, T, TARGET, TTC, V, Car, Lateral, Motion,
                    Scene, audit, envelope, motion)
from .planner import D, idm_accel, observed_forecast
from .response import follower

LANES = (1.75, 5.25, 8.75)
FOLLOW_BAND = 2.4
ROAD, DES, LIMIT, CYCLE = 960., 28., 48., .5
BASE = (1., .25, .25)
BRANCHES = ("open_release", "platoon_bottleneck", "aggressive_window")
REGIMES = ("S1", "S2", "S3", "S4")
CONFIG = FsmConfig(preparation_time=1., execution_timeout=6., cooldown_time=2.,
                   minimum_confidence=0., minimum_improvement=.008)
KEEP, LEFT, RIGHT = Maneuver.KEEP, Maneuver.LEFT, Maneuver.RIGHT
HV = (V.T@V/len(T) + .5*np.outer(V[-1], V[-1]))/DES**2
QV = 2*(V.mean(axis=0)+.5*V[-1])/DES**2
HA = np.eye(4)/16.
JERK_SCALE = np.diag([CYCLE**-2, 1., 1., 1.])
HJ = D.T@JERK_SCALE@D/16.
# Segment endpoints suffice for the speed box by linearity.
ENDS = V[40::40]
SPEED = np.vstack((ENDS, -ENDS))
APPROACH = S+TTC*V
BOUNDS = [(-3., 2.)]*4


def quadratic(car, weights):
    wv, wa, wj = weights
    h = wv*HV + wa*HA + wj*HJ
    q = wv*(car.v-DES)*QV
    q[0] -= wj*car.a*JERK_SCALE[0, 0]/8.
    return h, q


def objective(car, u, weights=BASE):
    wv, wa, wj = weights
    e = (car.v+V@u-DES)/DES
    d = D@u
    d[0] -= car.a
    return float(wv*(e@e/len(T)+.5*e[-1]**2)+wa*(u@HA@u)+wj*(d@JERK_SCALE@d)/16.)


def weighted_qp(car, box, obstacles, weights=BASE, *, reference=None, force_slsqp=False):
    """Fixed order per occupied lane. Buffers cover forecast and entry uncertainty."""
    h, q = quadratic(car, weights) if reference is None else (np.eye(4), np.full(4, -2.*reference))
    unc = np.linalg.solve(2.*h, -q)
    rows, rhs = [SPEED], [np.repeat([35.-car.v, car.v], 4)]
    free = car.s+car.v*T
    for path, lane, sign in obstacles:
        active = box.active(lane)
        if not active.any():
            continue
        k = np.flatnonzero(active)
        span = slice(max(0, k[0]-1), k[-1]+2)
        base = sign*(path.x-free)-box.dx
        buffer = 4.5 if sign > 0 else .3
        rows.extend((sign*S[span], sign*APPROACH[span]))
        rhs.extend((base[span]-GAP-buffer, (base-TTC*sign*(car.v-path.v))[span]-buffer))
    a, b = np.concatenate(rows), np.concatenate(rhs)
    if not force_slsqp and np.all((unc >= -3.) & (unc <= 2.)) and np.max(a@unc-b) <= -1e-7:
        return unc
    result = minimize(lambda u: u@h@u+q@u, np.clip(unc, -3., 2.), method="SLSQP",
                      jac=lambda u: 2*h@u+q, bounds=BOUNDS,
                      constraints=dict(type="ineq", fun=lambda u: b-a@u, jac=lambda u: -a),
                      options=dict(ftol=1e-7, maxiter=35))
    if result.success and np.max(a@result.x-b) <= 1e-6:
        return result.x
    return None


@dataclass(frozen=True)
class Vehicle:
    vid: int
    idx: int
    style: float
    free_speed: float
    driver: bool
    car: Car


@dataclass(frozen=True)
class Case:
    regime: str
    idx: int
    ego: Car
    traffic: tuple
    phase: float
    branch: str = ""


def make_case(regime, seed, shift=False):
    """Initial conditions at -4 s. Distances specify coasting offsets at time zero."""
    r = Random(seed*10+REGIMES.index(regime))
    uniform = r.uniform
    idx = 1 if regime == "S4" else 0
    speed = uniform(20., 22.) if regime != "S1" else uniform(21., 23.)
    slow, fast, scale = (1.5, 1.5, .8) if shift else (0., 0., 1.)
    truck = uniform(17.5, 19.) if regime == "S3" else 18.5
    medium = uniform(21.5, 23.)
    express = uniform(28.5, 30.5)
    # Each tuple is (signed net clearance, cruise speed).
    layouts = {
        "S1": [(39, truck), (34, uniform(26., 27.)), (45, 27.)],
        "S2": [(35, truck), (112, 29.), (58, express)],
        "S3": [(37, truck), (44, medium), (64, express)],
        "S4": [(49, uniform(22., 24.)), (40, uniform(24., 25.)), (51, express)]}
    rears = {"S1": [(-55, 19), (-43, 23), (-70, 25)],
             "S2": [(-56, 20), (-45, 23.6), (-40, 27)],
             "S3": [(-62, 19), (-48, 22), (-74, 24)],
             "S4": [(-44, 23), (-64, 22), (-55, 27)]}
    vehicles = []

    def add(i, gap, v, driver, pair=False):
        h = uniform(.68, .88) if pair else uniform(.65, .95 if shift and r.random()<.65 else 2.25)
        # Keep the passing pair in a compact platoon until the downstream release.
        jitter = uniform(-5., 5.)
        offset = (gap+(jitter*.25 if pair else jitter))*scale + (LENGTH if gap > 0 else -LENGTH)
        free = (30.+fast if pair else min(35., v+2.)) if driver else v
        vehicles.append(Vehicle(len(vehicles), i, h, free, driver, Car(offset-4*v, v)))

    for i, ((gap, v), (back, rv)) in enumerate(zip(layouts[regime], rears[regime])):
        add(i, gap, v+(-slow if i == 0 or i == idx else fast), False)
        pair = regime == "S2" and i == 1
        if pair:
            add(i, -10, 23.6+fast, False, True)
        if regime == "S1" and i == 0:
            add(i, 105, 23.5-slow, False)
        add(i, back, rv+uniform(-1., 1.)*(.15 if pair else 1.)+(fast if i != idx else 0.), True, pair)
    return Case(regime, idx, Car(-4*speed, speed), tuple(vehicles), uniform(-1., 1.))


def make_divergent_case(base_seed, branch):
    if branch not in BRANCHES:
        raise ValueError(branch)
    r = Random(base_seed)
    speed = r.uniform(20.6, 21.4)
    cars = []

    def add(i, gap, v, driver=False):
        offset = gap + (LENGTH if gap > 0 else -LENGTH)
        cars.append(Vehicle(len(cars), i, r.uniform(.85, 1.85), v, driver, Car(offset-4*v, v)))

    add(0, r.uniform(1., 4.), 20.5)
    add(0, -45., 20., True)
    add(1, r.uniform(23., 27.), 20.5)
    add(1, -55., 20., True)
    add(2, r.uniform(5., 8.), 21.)
    add(2, r.uniform(-13., -10.), 20.8)
    case = Case("S4", 1, Car(-4*speed, speed), tuple(cars), r.uniform(-1., 1.), branch)
    # The specified clearance is at t=0. Subtract the displacement caused by
    # pre-observation oscillation from the coasting offset at t=-4.
    leader = cars[2]
    car = leader.car
    for step in range(8):
        car = advance(car, scripted_accel(case, replace(leader, car=car), -4.+(step+1)*CYCLE, CYCLE), CYCLE)
    drift = car.s - (leader.car.s + 4.*leader.car.v)
    cars[2] = replace(leader, car=leader.car._replace(s=leader.car.s-drift))
    return replace(case, traffic=tuple(cars))


def ramp(z):
    z = max(0., min(1., z))
    return z*z*(3.-2.*z)


def wave(t):
    return 1.25*sin(2*pi*t/4.5) + .95*sin(2*pi*t/7.5)


def profile(case, vehicle, t):
    v, i = vehicle.free_speed, vehicle.idx
    age = t-case.phase
    if case.branch:
        # The passing car stays alongside the platoon until the common prefix ends.
        if t <= 8.:
            return v + (.68*wave(age)*ramp((t+3)/3) if i != 2 else 0.)
        if case.branch == BRANCHES[0]:
            return 30.5 if vehicle.vid != 5 else 20.
        if case.branch == BRANCHES[1]:
            return 30.5 if t > 30. else 18.7 + wave(age)
        if i == 2:
            return 29.5 if vehicle.vid == 4 else 31.5 if t < 13. else 29.5
        return 18.8 + wave(age) if t < 25. else 29.5
    if case.regime == "S2" and i == 1 and v < 26.:
        return v+5.9*ramp((age-10.)/5.)
    if case.regime == "S1":
        if i == 0 and vehicle.vid == 0:
            return v + (19.5+wave(age)-v)*ramp((t-1.)/2.) if age < 18. else 24.
        return v+(18.5+.5*i+wave(age)-v)*(ramp((age-10)/6)-ramp((age-24)/6))
    if case.regime == "S4" and i == 1:
        return v+(19.+wave(age)-v)*(ramp((age-7)/5)-ramp((age-24)/6))
    if i == case.idx or (case.regime == "S3" and i == 1):
        # A finite slow zone clears downstream, including for cars that remain in lane.
        release = 22. if case.regime == "S2" else 18.
        center = max(19.6, v)
        return v + (center+wave(age)-v)*ramp((t-1.)/2.) if age < release else 29.5
    return v


def scripted_accel(case, vehicle, end, dt, upper=1.8):
    target = profile(case, vehicle, end)
    return max(-2.2, min(1.8, upper, (target-vehicle.car.v)/dt))



def nearby(cars, idx, x):
    front = rear = None
    for c in cars:
        if c.idx != idx:
            continue
        if c.car.s >= x:
            if front is None or c.car.s < front.car.s:
                front = c
        elif rear is None or c.car.s > rear.car.s:
            rear = c
    return front, rear


def leader(cars, idx, car):
    f, _ = nearby(cars, idx, car.s+.00001)
    return (f.car, f.vid) if f else (Car(car.s+10000., DES), None)


def lead(cars, idx, car):
    return leader(cars, idx, car)[0]


def abort_path(locked, now):
    return replace(locked.returning(now), target=locked.y, duration=2.25)


@dataclass
class Choice:
    path: Lateral
    u: np.ndarray
    cost: float
    gap: float
    ttc: float


@dataclass
class CorridorLog:
    """Optional record of weights received by the solver and actual response queries."""
    plans: list = field(default_factory=list)
    responses: dict[tuple[float, int], tuple[Belief, Belief]] = field(default_factory=dict)


class CorridorGame(StackelbergLaneChange):
    """Only measured traffic states and their posteriors enter the game."""
    def __init__(self, traffic, mobil=False, *, estimator: HeadwayModel | None = None,
                 log: CorridorLog | None = None):
        super().__init__()
        self.models = {c.vid: Calibrated("continuous", calibration(), estimator=estimator) for c in traffic}
        self.leaders = {}
        self.log = log
        self.mobil = mobil

    def observe(self, now, cars, ego, y):
        for c in cars:
            model = self.models[c.vid]
            front, ident = leader(cars, c.idx, c.car)
            # Keep the old centreline rule for archived policy replay. Shared
            # inference follows the simulator's actual vehicle-following band.
            band = FOLLOW_BAND if model.estimator is not None else 1.75
            if abs(y-LANES[c.idx]) < band and c.car.s < ego.s < front.s:
                front, ident = ego, "ego"
            if model.estimator is not None:
                if self.leaders.get(c.vid) != ident:
                    model.history.clear()  # No acceleration interval can straddle a change of leader.
                self.leaders[c.vid] = ident
            model.observe(now, Scene(ego, c.car, front, front))

    def support(self, vid):
        model = self.models[vid]
        classes = group_headways(model.belief) if model.estimator is not None else model.belief
        return credible_belief(classes, .85)

    def responses(self, rear, trajectory, box, path, now):
        model = self.models[rear.vid]
        relative = box._replace(y=box.y+TARGET-path.target)
        k = min(len(T)-1, max(0, round((path.start+path.duration/2-now)/DT)))
        state = Following(rear.car.v, max(0., trajectory.v[k]),
                          max(.01, trajectory.x[k]-rear.car.s-rear.car.v*T[k]-LENGTH))
        intrusion = T[np.flatnonzero(relative.active(TARGET))[0]]
        support = self.support(rear.vid)
        if self.log is not None:
            # Repeated candidate solves at the same instant use exactly the same evidence.
            self.log.responses[now, rear.vid] = (model.belief, support)
        for h, p in support.items():
            pref = model.fit.command(state, h, model.acceleration)
            yield p, follower(rear.car, trajectory, relative, headway=h,
                              onset_s=intrusion if h <= .9 else max(0., path.start+.4-now), command=pref)

    def evaluate(self, ego, cars, idx, path, now, weights, change, forecasts, bound):
        target = LANES.index(path.target)
        y, dy, _ = path.at(now+T)
        box = envelope(y, dy, ego.v)
        rear = nearby(cars, target, ego.s)[1] if change else None
        interactive = rear is not None and not box.active(path.target)[0]
        obstacles = []
        for c in cars:
            if not box.active(LANES[c.idx]).any():
                continue
            if interactive and c == rear:
                continue
            sign = 1 if c.car.s >= ego.s else -1
            if c.vid not in forecasts:
                forecasts[c.vid] = observed_forecast(c.car)
            obstacles.append((forecasts[c.vid], LANES[c.idx], sign))
        ref = idm_accel(ego, lead(cars, target, ego), free_speed=DES) if self.mobil else None
        paths = []
        for _ in range(3):
            u = weighted_qp(ego, box, obstacles+paths, weights, reference=ref)
            if u is None:
                return None
            cost = objective(ego, u, weights)+.004*change
            if not self.mobil and cost >= bound+1e-6:
                return None
            traj = motion(ego, u)
            box = envelope(y, dy, traj.v)
            if not interactive:
                break
            trend = observed_forecast(rear.car)
            early = slice(0, 12)
            if not audit(Motion(traj.x[early], traj.v[early]), envelope(y[early], dy[early], traj.v[early]),
                         [(Motion(trend.x[early], trend.v[early]), path.target)]).safe:
                return None
            # Reject merges requiring immediate hard braking even under coasting.
            entry = np.flatnonzero(box.active(path.target))[0]
            distance = traj.x[entry]-trend.x[entry]-box.dx[entry]
            if distance < max(GAP+5., (TTC+2.)*(trend.v[entry]-traj.v[entry])+6.):
                return None
            answers = list(self.responses(rear, traj, box, path, now))
            if any(r.acceleration.min() < -2.8 for _, r in answers):
                return None
            paths = [(r.path, path.target, -1) for _, r in answers]
            if audit(traj, box, [(p, l) for p, l, _ in paths]).safe:
                break
        check = audit(traj, box, [(p, l) for p, l, _ in obstacles+paths])
        if not check.safe:
            return None
        if self.mobil:
            gain = ref-idm_accel(ego, lead(cars, idx, ego), free_speed=DES)
            loss = 0.
            if rear:
                after = idm_accel(rear.car, ego)
                if after < -2.8:
                    return None
                loss = idm_accel(rear.car, lead(cars, target, rear.car))-after
            old = nearby(cars, idx, ego.s)[1]
            if change and old:
                loss += idm_accel(old.car, ego)-idm_accel(old.car, lead(cars, idx, ego))
            cost = .2*change-gain+.3*loss
        return Choice(path, u, cost, check.gap, check.ttc)

    def plan(self, ego, cars, idx, now, weights, locked=None, allowed=True):
        if self.log is not None:
            self.log.plans.append((now, *weights))
        paths = [(KEEP, Lateral(now, LANES[idx], LANES[idx]))]
        if locked:
            move = KEEP if locked.target == LANES[idx] else LEFT if locked.target > LANES[idx] else RIGHT
            paths = [(move, locked)]
        elif allowed:
            for move, j in ((LEFT, idx+1), (RIGHT, idx-1)):
                if 0 <= j < len(LANES):
                    paths.append((move, Lateral(now, LANES[j], LANES[idx])))
        choices, forecasts = {}, {}
        for move, path in paths:
            bound = np.inf
            if move != KEEP and KEEP in choices and not self.mobil:
                # An unconstrained lower bound certifies dominance before follower search.
                bound = choices[KEEP].cost
                h, q = quadratic(ego, weights)
                if objective(ego, np.linalg.solve(2*h, -q), weights)+.004 >= bound:
                    continue
            p = self.evaluate(ego, cars, idx, path, now, weights, move != KEEP, forecasts, bound)
            if p:
                choices[move] = p
        scores = {m: CandidateScore(m, float(p.u[0]), 0., p.cost, 0., 0., 0., True, p.gap, p.gap, p.ttc)
                  for m, p in choices.items()}
        return self.select(scores, {m: (s,) for m, s in scores.items()}), choices


def advance(car, a, dt):
    return Car(car.s+dt*(car.v+.5*dt*a), max(0., min(35., car.v+dt*a)), a)


def replay(trace, subdivisions=1):
    """Each row stores exact polynomial initial data for ten 50 ms physics steps."""
    rows = np.atleast_2d(trace)
    dt = np.minimum(rows[:, 1, None], np.arange(10*subdivisions+1)*(DT/subdivisions))
    x, v, a = (rows[:, i, None] for i in range(2, 5))
    path = Lateral(*(rows[:, i, None] for i in range(5, 11)))
    y, dy, _ = path.at(rows[:, 0, None]+dt)
    ego = Motion(x+dt*(v+.5*dt*a), v+dt*a)
    others = []
    for j in range(11, rows.shape[1], 4):
        s, speed, acc = (rows[:, i, None] for i in range(j+1, j+4))
        others.append((Motion(s+dt*(speed+.5*dt*acc), speed+dt*acc), rows[0, j]))
    return ego, envelope(y, dy, ego.v), others


def measure(trace, subdivisions=20):
    return audit(*replay(trace, subdivisions))


class Corridor:
    def __init__(self, case, mobil=False, *, estimator=None, log=None):
        self.case, self.ego, self.idx, self.cars = case, case.ego, case.idx, case.traffic
        self.game = CorridorGame(self.cars, mobil, estimator=estimator, log=log)
        self.fsm = LaneChangeFsm(CONFIG)
        self.locked = None
        self.now, self.y, self.jerk = -4., LANES[self.idx], 0.
        self.changes = self.aborts = self.fallbacks = 0
        self.trace, self.history = [], []
        self.observe()
        for _ in range(8):
            self.integrate(Lateral(self.now, self.y, self.y), 0., CYCLE)
        self.trace = []

    def observe(self):
        self.game.observe(self.now, self.cars, self.ego, self.y)
        if self.now <= 0:
            self.history.append((self.now, self.ego, self.cars))

    def integrate(self, path, a, dt):
        e, t = self.ego, self.now
        row = [t, dt, e.s, e.v, a, path.start, path.target, path.y, path.vy, path.ay, path.duration]
        cars = []
        yend = float(path.at(t+dt)[0])
        for c in self.cars:
            car = c.car
            front = lead(self.cars, c.idx, car)
            follows = (car.s < e.s < front.s and
                       min(abs(self.y-LANES[c.idx]), abs(yend-LANES[c.idx])) < FOLLOW_BAND)
            if c.driver:
                acc = idm_accel(car, e if follows else front, c.style, c.free_speed)
            else:
                upper = idm_accel(car, e, c.style, c.free_speed) if follows else 1.8
                acc = scripted_accel(self.case, c, t+dt, dt, upper)
            acc = max(-car.v/dt, min((35.-car.v)/dt, acc))
            row.extend((LANES[c.idx], car.s, car.v, acc))
            cars.append(replace(c, car=advance(car, acc, dt)))
        self.trace.append(row)
        self.ego, self.cars, self.now = advance(e, a, dt), tuple(cars), t+dt
        self.jerk, self.y = (a-e.a)/CYCLE, yend
        self.observe()

    def cycle(self, weights):
        now, e = self.now, self.ego
        complete = False
        if self.locked and now >= self.locked.start+self.locked.duration:
            if self.locked.target != LANES[self.idx]:
                self.idx = LANES.index(self.locked.target)
                self.changes += 1
                complete = True
            self.locked = None
        args = (e, self.cars, self.idx, now, weights)
        decision, choices = self.game.plan(*args, self.locked, self.fsm.state in (
            LaneChangeState.LANE_KEEPING, LaneChangeState.PREPARATION))
        cmd = self.fsm.update(decision, CYCLE, complete)
        if cmd.trigger:
            self.locked = choices[cmd.trigger].path
        if cmd.abort:
            self.aborts += 1
            self.locked = abort_path(self.locked, now)
            _, choices = self.game.plan(*args, self.locked)
        path = self.locked or Lateral(now, self.y, self.y)
        p = choices.get(cmd.locked_maneuver if cmd.state == LaneChangeState.EXECUTION else KEEP)
        if p:
            a = float(p.u[0])
        else:
            self.fallbacks += 1
            # Never change lateral authority. Brake for the closest occupied leader,
            # avoid braking into a closing rear car if the forward path is clear.
            y = path.at(now+T[:21])[0]
            leaders = [c.car for c in self.cars if c.car.s > e.s and
                       np.min(abs(y-LANES[c.idx])) < 2.4]
            a = min([0.]+[max(-3., (c.s-e.s-LENGTH-GAP-4.5+(TTC+1)*(c.v-e.v))/(TTC+.5))
                          for c in leaders])
        a = max(-e.v/CYCLE, min((35.-e.v)/CYCLE, a))
        dt = CYCLE
        if advance(e, a, dt).s >= ROAD:
            dt = 2*(ROAD-e.s)/(e.v+sqrt(max(0., e.v**2+2*a*(ROAD-e.s))))
        self.integrate(path, a, dt)

    @property
    def done(self):
        return self.ego.s >= ROAD-1e-7 or self.now >= LIMIT
