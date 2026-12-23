"""Four-variable convex QP and finite-horizon leader candidates for trajectory planning."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from core.behavior import Following, idm
from core.game import StackelbergLaneChange
from core.types import CandidateScore, Maneuver
from .model import (GAP, HOME, LENGTH, S, STAY, T, TARGET, TTC, V, Audit, Lateral,
                    Motion, Scene, audit, coast, envelope, motion, DEFAULT_DES, START_TIMES)
from .response import follower
from .calibrated import Calibrated, FITTED

D = np.eye(4) - np.eye(4, k=-1)
Q = V.T @ V / (len(T)*DEFAULT_DES**2) + .15*np.eye(4)/36 + .2*D.T@D/4
LIMITS = np.vstack((V, -V, D, -D))
METHODS = ("M1", "M2", "MPC", "IDM_MOBIL", "M1_no_brake_cost")


def objective(car, desired=DEFAULT_DES):
    previous = np.array([car.a, 0., 0., 0.])
    q = 2*(car.v-desired)*V.mean(axis=0)/desired**2 - .1*D.T @ previous
    rhs = np.r_[np.full(len(T), 35-car.v), np.full(len(T), car.v), .8+previous, .8-previous]
    return q, rhs


def qp(car, box, obstacles, reference=None, desired=DEFAULT_DES, *, cost_terms=None):
    """Each obstacle has an explicit order (+1 ahead, -1 behind) during overlap."""
    q, rhs = objective(car, desired)
    constraints, bounds = [LIMITS], [rhs]
    for other, lane, sign in obstacles:
        active = box.bracket(lane)
        if not active.any():
            continue
        base = sign*(other.x - car.s - car.v*T) - box.dx
        closing = sign*(car.v - other.v)
        # A small optimization buffer avoids accepting numerical boundary errors.
        constraints.extend((sign*S[active], sign*(S + TTC*V)[active]))
        bounds.extend((base[active]-GAP-.05, (base - TTC*closing)[active]-.05))
    a, b = np.vstack(constraints), np.concatenate(bounds)
    if np.any(np.minimum(-3*a, 2*a).sum(axis=1) > b+1e-8):
        return None
    # The MOBIL benchmark tracks IDM commands through the same feasibility filter.
    hessian = Q if reference is None else np.eye(4)
    if reference is None and desired != DEFAULT_DES:
        hessian = Q + (1/desired**2 - 1/DEFAULT_DES**2)*(V.T @ V)/len(T)
    if reference is not None:
        q = -2*np.full(4, reference)
    if cost_terms is not None:
        if reference is not None:
            raise ValueError("Reference tracking and weight adaptation are separate controls")
        # Cost-only substitution. All four-interval feasibility checks above,
        # including the acceleration increment limits, remain in force.
        hessian, q = cost_terms
    result = minimize(lambda u: u@hessian@u + q@u, np.zeros(4), jac=lambda u: 2*hessian@u + q,
                      method="SLSQP", bounds=[(-3., 2.)]*4,
                      constraints={"type": "ineq", "fun": lambda u: b-a@u, "jac": lambda u: -a},
                      options={"ftol": 1e-9, "maxiter": 50})
    if not result.success or not np.all(np.isfinite(result.x)) or np.max(a@result.x-b) > 1e-6:
        return None
    return result.x


@dataclass
class Plan:
    u: np.ndarray
    path: Lateral
    order: int
    check: Audit
    cost: float
    rear_braking: float
    cv_feasible: bool


def observed_forecast(car):
    # Fixed-weight MPC comparator. Extrapolate measured acceleration for one second.
    t = np.minimum(T, 1.)
    a = np.clip(car.a, -car.v, 35.-car.v)
    return Motion(car.s+car.v*T+a*t*(T-.5*t), car.v+a*t)


def evaluate(scene, now, path, order, method, headway=1.3, response_weight=.15, fitted=None):
    car, adj, front, current = scene
    y, dy, _ = path.at(now+T)
    box = envelope(y, dy, car.v)
    obstacles = [(coast(front), TARGET, 1), (coast(current), HOME, 1)]
    cv = coast(adj)
    active = box.active(TARGET)
    forecast = observed_forecast(adj) if method == "MPC" else cv
    if method in FITTED and fitted is None:
        raise ValueError("Missing calibration")
    interact = method in ("M1", "M1_no_brake_cost", *FITTED) and order < 0 and active.any()
    if active.any() and order < 0 and adj.s >= car.s:
        return None
    if active.any() and order > 0 and adj.s < car.s:
        # Can the car pass before the first physical overlap even with maximum ego braking?
        k = np.flatnonzero(active)[0]
        if forecast.x[k] - (car.s + car.v*T[k] - 1.5*T[k]**2) < box.dx[k]+GAP:
            return None
    # Keep the CV result only as a diagnostic and as the no-interaction baseline.
    reference = None
    if method == "IDM_MOBIL":
        lead = (front if order < 0 else adj) if active[0] else current
        reference = idm_accel(car, lead)
    nominal = qp(car, box, obstacles + [(forecast, TARGET, order)], reference)
    forecasts = [forecast]
    brake = 0.
    if interact:
        def responses(trajectory):
            if fitted is not None:
                return fitted.responses(adj, trajectory, path.start + path.duration/2 - now)
            shape = envelope(y, dy, trajectory.v)
            return [(1., follower(adj, trajectory, shape, headway=headway))]

        # A trial respecting the two leaders can be evaluated even if the rear
        # blocks the nominal plan. A trial is never sent to the executor.
        u = qp(car, box, obstacles)
        if u is None:
            return None
        for _ in range(3):
            trial = motion(car, u)
            box = envelope(y, dy, trial.v)
            paths = [(r.path, TARGET, order) for _, r in responses(trial)]
            updated = qp(car, box, obstacles + paths)
            if updated is None:
                return None
            converged = np.max(np.abs(updated-u)) < 1e-5
            u = updated
            if converged:
                break
        final = motion(car, u)
        checked = responses(final)
        forecasts = [r.path for _, r in checked]
        brake = sum(p*float(np.mean(np.minimum(r.acceleration, 0.)**2)/16.) for p, r in checked)
    elif nominal is not None:
        u = nominal
    else:
        return None
    final = motion(car, u)
    box = envelope(y, dy, final.v)
    active = box.active(TARGET)
    if any(np.any(order*(f.x[active] - final.x[active]) <= 0) for f in forecasts):
        return None
    check = audit(final, box, [(x, lane) for x, lane, _ in obstacles] + [(f, TARGET) for f in forecasts])
    if not check.safe:
        return None
    # Last reversible stage. Do not commit to overlap on a promise of future
    # braking. Verify the first second against the observed short-term trend.
    if path.target == TARGET and 0. < now-path.start < 1. and order < 0:
        trend = observed_forecast(adj)
        early = T <= 1.
        immediate = audit(Motion(final.x[early], final.v[early]),
                          envelope(y[early], dy[early], final.v[early]),
                          [(Motion(trend.x[early], trend.v[early]), TARGET)])
        if not immediate.safe:
            return None
    change = path.target == TARGET and path.y != TARGET
    cost = (np.mean(((final.v-DEFAULT_DES)/DEFAULT_DES)**2) + .15*np.mean((u/3)**2)
            + .2*np.mean(np.diff(np.r_[car.a, u])**2)
            + (.025 + .005*max(0., path.start-now) if change else 0.))
    if method in ("M1", *FITTED):
        cost += response_weight*brake
    return Plan(u, path, order, check, float(cost), brake, nominal is not None)


def idm_accel(car, leader, headway=1.3, free_speed=30.):
    gap = leader.s - car.s - LENGTH
    return idm(Following(car.v, leader.v, max(.01, gap)), headway, free_speed)


def mobil_score(scene, plan):
    """Isolated MOBIL incentive with one affected neighbour. No old-lane follower."""
    ego, adj, front, current = scene
    change = plan.path.target == TARGET
    leader = front if change else current
    loss = 0.
    if change:
        if adj.s > ego.s:
            leader = adj
        else:
            after = idm_accel(adj, ego)
            if after < -4.:
                return None
            loss = idm_accel(adj, front) - after
    gain = idm_accel(ego, leader) - idm_accel(ego, current)
    plan.cost = float(.2*change - gain + .3*loss)
    return plan


class TrajectoryGame(StackelbergLaneChange):
    """The shared game selector is the sole source of intent for the study."""

    def __init__(self, method, headway=1.3, calibration=None):
        super().__init__()
        if method not in METHODS + FITTED:
            raise ValueError(method)
        if method in FITTED and not calibration:
            raise ValueError("Missing cut-in calibration")
        self.fitted = Calibrated(method, calibration) if method in FITTED else None
        self.method = method
        self.headway = headway

    def plan(self, scene: Scene, now, locked=None):
        if locked is None:
            paths = [(Maneuver.KEEP, STAY)] + [(Maneuver.LEFT, Lateral(now+delay))
                                               for delay in START_TIMES]
        else:
            # A finished merge or a return is not a new request for the FSM.
            merging = locked.target == TARGET and now < locked.start+locked.duration
            paths = [(Maneuver.LEFT if merging else Maneuver.KEEP, locked)]
        choices = {}
        for m, path in paths:
            for order in ((-1, 1) if path != STAY else (1,)):
                p = evaluate(scene, now, path, order, self.method, self.headway, fitted=self.fitted)
                if p is not None and self.method == "IDM_MOBIL" and locked is None:
                    p = mobil_score(scene, p)
                if p is not None:
                    choices.setdefault(m, []).append(p)
        best = {m: min(group, key=lambda p: p.cost) for m, group in choices.items()}
        scores = {m: CandidateScore(m, float(p.u[0]), 0., p.cost, 0., 0., 0., True,
                                    p.check.gap, p.check.gap, p.check.ttc) for m, p in best.items()}
        return self.select(scores, {m: (score,) for m, score in scores.items()}), best
