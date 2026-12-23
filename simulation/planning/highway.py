"""Chapter 3 highway experiment. The environment owns latent driver parameters."""
from dataclasses import replace
from math import sqrt
from time import perf_counter_ns

import numpy as np
from scipy.optimize import root

from core import FsmConfig, LaneChangeFsm, Maneuver
from core.behavior import Belief, Following, credible_belief, group_headways
from core.cutin import US101_RESPONSE
from core.headway import RECALIBRATED_MODEL, SHARED, THESIS_MODEL, cruising_speed
from core.fsm import LaneChangeState
from core.game import StackelbergLaneChange
from core.types import CandidateScore
from .calibrated import Calibrated
from .model import (Car, Scene, Lateral, Motion, STAY, DT, HOME, TARGET, LENGTH,
                    T, audit, coast, envelope, motion)
from .planner import Plan, idm_accel, mobil_score, observed_forecast, qp
from .response import follower
from .refinement import TemperedModel
from .world import advance, measure, sample

ROAD, DES, V0 = 320., 28., 23.5
HISTORY, RIDGE, FIXED, PRIOR, OURS, MOBIL = METHODS = (
    "History_IDM_QP", "Cond_Ridge_QP", "Fixed_Game_QP", "Prior_Game_QP",
    "Ours_HetGame_QP", "IDM_MOBIL")
# Opt in explicitly. METHODS defines the archived six-method comparison.
UNIFIED = "Shared_Headway_Game_QP"
WITH_CAUSAL_RESPONSE = "Shared_Headway_Response_QP"
RECALIBRATED = "Calibrated_Headway_Game_QP"
THESIS = "Thesis_Headway_Game_QP"
THESIS_PRIOR = "Thesis_Prior_Game_QP"
THESIS_MEAN = "Thesis_Mean_Game_QP"
SHARED_METHODS = (UNIFIED, WITH_CAUSAL_RESPONSE, RECALIBRATED, THESIS, THESIS_PRIOR, THESIS_MEAN)


class _InvalidWarmupTrial(ValueError):
    """The unconstrained shooting step left the physical domain."""


def cruise_speed(rear, front, headway):
    """Nearest IDM free speed to 30 giving near-steady following at the design point."""
    return cruising_speed(Following(rear.v, front.v, max(.01, front.s-rear.s-LENGTH)), headway)


def warmup(rv, gap, slow, fast, spacing, style, *, following=idm_accel, free_speed=None):
    """Shoot for terminal RV speed and FV1 net gap with continuous IDM dynamics."""
    fast = max(fast, rv+1.5)
    free = cruise_speed(Car(0., rv), Car(spacing+LENGTH, fast), style) if free_speed is None else free_speed

    def integrate(x, speeds):
        r, f = Car(0., x[0]), Car(LENGTH+x[1], speeds[0])
        history = [(-4., r, f)]
        for i, speed in enumerate(speeds[1:], 1):
            r = advance(r, following(r, f, style, free), DT)
            f = advance(f, (speed-f.v)/DT, DT)
            if i % 10 == 0:
                history.append((i*DT-4., r, f))
        return history

    # Open-loop FV1 dip, then a smooth recovery over the final 1.5 s.
    t = np.arange(81)*DT

    def smooth(z):
        z = np.clip(z, 0., 1.)
        return z*z*(3-2*z)

    # Reduce excitation only if shooting would require speeding or a
    # shrinking FV1 gap. Never reset RV1 position, speed or acceleration.
    for depth in (5., 4., 3., 2., 1., .5):
        low = fast-depth
        speeds = 35.+(low-35.)*smooth(t/2.5)+depth*smooth((t-2.5)/1.5)

        def residual(x):
            if x[0] < 0 or not np.isfinite(x).all():
                raise _InvalidWarmupTrial
            _, r, f = integrate(x, speeds)[-1]
            return r.v-rv, f.s-r.s-LENGTH-spacing

        try:
            fit = root(residual, [rv, spacing])
        except _InvalidWarmupTrial:
            # Retry the next dip depth with the same requested terminal state.
            continue
        if fit.success and 0 < fit.x[0] <= 35 and 0 < fit.x[1] < spacing-.1 and max(abs(fit.fun)) < 1e-7:
            break
    else:
        raise ValueError((rv, gap, fast, spacing, style, "no feasible warmup"))
    history = integrate(fit.x, speeds)
    shift = -gap-LENGTH-history[-1][1].s
    return [(t, Scene(Car(t*V0, V0), a._replace(s=a.s+shift), b._replace(s=b.s+shift),
                      Car(48.+slow*t, slow))) for t, a, b in history]


def attention(style, signal_age, y):
    z = min(1., max(0., (style-.90)/.25))
    ramp = min(1., max(0., (signal_age-.4)/.6))
    signal = .65*z*z*(3-2*z)*ramp
    offset = min(1., max(0., (y-HOME)/(TARGET-HOME)*2))
    return signal + (1-signal)*offset


def driver(scene, y, signal_age, style, free_speed=30., *, following=idm_accel, signal_style=None):
    ego, rear, front, _ = scene
    base = following(rear, front, style, free_speed)
    if not rear.s < ego.s < front.s:
        return base
    weight = attention(style if signal_style is None else signal_style, signal_age, y)
    # Comfortable response to an indicated cut-in. A closing vehicle can
    # exceed comfort if matching speeds requires stronger deceleration.
    closing = max(0., rear.v-ego.v)
    required = closing**2/(2*max(.1, ego.s-rear.s-LENGTH))
    comfortable = max(-2.6-required, following(rear, ego, style, free_speed))
    return base + weight*(min(base, comfortable)-base)


def history_motion(rear, front, belief, free_speed=30.):
    """Posterior-mean IDM trajectory without an ego input."""
    states = [rear]
    for _ in T[1:]:
        rear = advance(rear, idm_accel(rear, front, belief.mean, free_speed), DT)
        front = advance(front, 0., DT)
        states.append(rear)
    return Motion(*np.asarray(states).T[:2])


class HighwayGame(StackelbergLaneChange):
    def __init__(self, method, calibration, refinement=None, *, support_rule=None):
        super().__init__()
        if method not in METHODS and method not in SHARED_METHODS:
            raise ValueError(method)
        if support_rule is not None and method not in (OURS, *SHARED_METHODS):
            raise ValueError("Posterior ablations require the online game")
        if method in SHARED_METHODS and refinement and refinement.evidence_floor:
            raise ValueError("An additional likelihood adjustment would change the shared posterior")
        self.support_rule = support_rule
        mode = "ridge" if method == RIDGE else "prior" if method in (PRIOR, FIXED, MOBIL, THESIS_PRIOR) else "continuous"
        estimator = SHARED if method in SHARED_METHODS else None
        if method == RECALIBRATED:
            estimator = RECALIBRATED_MODEL
        if method in (THESIS, THESIS_PRIOR, THESIS_MEAN):
            estimator = THESIS_MODEL
        if method == THESIS_MEAN and support_rule is not None:
            raise ValueError("The posterior mean control uses one continuous headway")
        self.model = Calibrated(mode, calibration, estimator=estimator)
        if method == WITH_CAUSAL_RESPONSE:
            self.model.fit = US101_RESPONSE
        self.refinement = refinement
        if refinement and refinement.evidence_floor and method == OURS:
            self.model = TemperedModel(mode, calibration, refinement.evidence_floor)
        self.method = method
        self.history_free_speed = 30.
        self.weights = None

    def set_weights(self, weights):
        if self.method not in SHARED_METHODS:
            raise ValueError("Weight transfer requires a shared six-point estimator")
        values = np.asarray(weights, dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Expected positive speed, acceleration and jerk weights")
        self.weights = tuple(map(float, values))

    @property
    def support(self):
        if self.method == FIXED:
            return Belief((1.3,), (1.,))
        # Preserve the raw distribution for prediction and logging. Never select
        # individual nodes before adding the probabilities within each style.
        belief = self.model.belief
        if self.method == THESIS_MEAN:
            return Belief((belief.mean,), (1.,))
        if self.method in SHARED_METHODS:
            belief = group_headways(belief)
        if self.support_rule is not None:
            return self.support_rule(belief)
        return credible_belief(belief)

    def responses(self, rear, ego, box, crossing, lag):
        if self.method == RIDGE:
            return self.model.responses(rear, ego, crossing)
        k = int(np.clip(round(crossing/DT), 0, len(T)-1))
        state = Following(rear.v, ego.v[k], max(.01, ego.x[k]-rear.s-rear.v*T[k]-LENGTH))
        answers = []
        for h, p in self.support.items():
            # Short-headway drivers cannot promise braking before lane intrusion.
            onset = T[np.flatnonzero(box.active(TARGET))[0]] if h <= .9 else lag
            pref = self.model.fit.command(state, h, self.model.acceleration,
                                          shortfall_only=self.method == WITH_CAUSAL_RESPONSE)
            if self.refinement and self.method in (PRIOR, OURS, *SHARED_METHODS):
                pref *= self.refinement.command_scale
            answers.append((p, follower(rear, ego, box, headway=h, onset_s=onset, command=pref)))
        return answers

    def evaluate(self, scene, now, path, order, forecast, lag):
        car, rear, front, current = scene
        y, dy, _ = path.at(now+T)
        box = envelope(y, dy, car.v)
        active = box.active(TARGET)
        changing = path.target == TARGET and now < path.start+path.duration
        obstacles = [(coast(front), TARGET, 1), (coast(current), HOME, 1)]
        qp_obstacles = obstacles
        if self.refinement and self.refinement.uncertainty:
            qp_obstacles = [obstacles[0], (self.refinement.leader(current), HOME, 1)]
        if active.any() and order < 0 and rear.s >= car.s:
            return None
        if active.any() and order > 0 and rear.s < car.s:
            k = np.flatnonzero(active)[0]
            if forecast.x[k] <= car.s+car.v*T[k]-1.5*T[k]**2+box.dx[k]:
                return None
        interactive = (changing and not active[0] and order < 0 and
                       self.method in (FIXED, PRIOR, OURS, RIDGE, *SHARED_METHODS))
        ref = None
        if self.method == MOBIL:
            ref = idm_accel(car, (front if order < 0 else rear) if active[0] else current)
        forecasts = [forecast] if active.any() else []
        if active[0] and order < 0:
            # After entry constrain the immediate trend. Continue monitoring at 2 Hz.
            forecasts = [observed_forecast(rear)]
        qp_forecasts = forecasts
        if self.refinement and changing and order > 0 and not active[0]:
            qp_forecasts = [self.refinement.passed_vehicle(f) for f in forecasts]
        terms = None
        if self.weights is not None:
            from .multilane import quadratic
            terms = quadratic(car, self.weights)
        u = qp(car, box, qp_obstacles + ([] if interactive else
               [(f, TARGET, order) for f in qp_forecasts]), ref, desired=DES, cost_terms=terms)
        brake = 0.
        for step in range(4):
            if u is None:
                return None
            ego = motion(car, u)
            box = envelope(y, dy, ego.v)
            if not interactive:
                break
            responses = self.responses(rear, ego, box, path.start+path.duration/2-now, lag)
            forecasts = [r.path for _, r in responses]
            if any(r.acceleration.min() < -2.8 for _, r in responses):
                return None
            brake = sum(p*np.mean(np.minimum(0., r.acceleration)**2) for p, r in responses)
            if audit(ego, box, [(f, TARGET) for f in forecasts]).safe:
                break
            if step < 3:
                u = qp(car, box, qp_obstacles+[(f, TARGET, order) for f in forecasts],
                       desired=DES, cost_terms=terms)
        active = box.active(TARGET)
        if any(np.any(order*(f.x[active]-ego.x[active]) <= 0) for f in forecasts):
            return None
        check = audit(ego, box, [(o, lane) for o, lane, _ in obstacles]+[(f, TARGET) for f in forecasts])
        if not check.safe:
            return None
        if changing and order < 0 and not active[0]:
            # One 2 Hz control cycle plus a single integration step.
            early = T <= .55
            trend = observed_forecast(rear)
            if not audit(Motion(ego.x[early], ego.v[early]), envelope(y[early], dy[early], ego.v[early]),
                         [(Motion(trend.x[early], trend.v[early]), TARGET)]).safe:
                return None
        # Compare every QP candidate on ego motion and timing alone.
        if self.weights is None:
            cost = (np.mean(((ego.v-DES)/DES)**2) + .5*((ego.v[-1]-DES)/DES)**2
                    + .15*np.mean((u/3)**2) + .05*np.mean(np.diff(np.r_[car.a, u])**2))
        else:
            from .multilane import objective
            cost = objective(car, u, self.weights)
        cost += .012+.005*max(0., path.start-now) if changing else 0.
        return Plan(u, path, order, check, float(cost), float(brake), False)

    def plan(self, scene, now, locked=None, signal_age=0.):
        forecast = (history_motion(scene.adjacent, scene.front, self.model.belief, self.history_free_speed)
                    if self.method == HISTORY else coast(scene.adjacent))
        if locked is None:
            paths = [(Maneuver.KEEP, STAY), (Maneuver.LEFT, Lateral(now)),
                     (Maneuver.LEFT, Lateral(now+1.))]
        else:
            merging = locked.target == TARGET and now < locked.start+locked.duration
            paths = [(Maneuver.LEFT if merging else Maneuver.KEEP, locked)]
        best = {}
        for m, path in paths:
            for order in ((1,) if path == STAY else (-1, 1)):
                plan = self.evaluate(scene, now, path, order, forecast, max(0., .4-signal_age))
                if plan and self.method == MOBIL and locked is None:
                    plan = mobil_score(scene, plan)
                if plan and (m not in best or plan.cost < best[m].cost):
                    best[m] = plan
        scores = {m: CandidateScore(m, float(p.u[0]), 0., p.cost, 0., 0., 0., True,
                                    p.check.gap, p.check.gap, p.check.ttc) for m, p in best.items()}
        return self.select(scores, {m: (s,) for m, s in scores.items()}), best


def initialize(history, method, calibration, *, refinement=None, support_rule=None):
    game = HighwayGame(method, calibration, refinement, support_rule=support_rule)
    # At decision time all warmup observations are available. Fit one
    # nuisance speed per hypothesis from the observed cruising state alone.
    _, (ego, rear, front, current) = history[-1]
    if method not in SHARED_METHODS:
        game.model.free_speeds = tuple(cruise_speed(rear, front, h) for h in game.model.prior.headways)
    for t, scene in history:
        game.model.observe(t, scene)
    game.history_free_speed = cruise_speed(rear, front, game.model.belief.mean)
    return game


def run(history, style, method, calibration, *, experiment=None, plant=None, refinement=None, events=None,
        support_rule=None, plan_log=None, cost_policy=None):
    # Only measured states are visible to the planner. Keep the plant and audit
    # on true states even when a robustness trial perturbs the observation.
    observations = history if experiment is None else [(t, experiment.observe(t, s)) for t, s in history]
    game = initialize(observations, method, calibration, refinement=refinement, support_rule=support_rule)
    measured = observations[-1][1]
    previous_accel = measured.ego.a
    confirmed_lane = 0
    initial = game.model.belief
    initial_support = (game.support if support_rule is not None or method in SHARED_METHODS
                       else credible_belief(initial))
    scene = history[-1][1]
    free = cruise_speed(scene.adjacent, scene.front, style)
    fsm = LaneChangeFsm(FsmConfig(preparation_time=1., execution_timeout=6.,
                                 minimum_confidence=0., minimum_improvement=0.))
    locked = None
    rows = [sample(0., scene, STAY) if plant is None else plant.initial_row]
    signal_age = 0.
    aborts = 0
    order = "none"
    status = "timeout"
    for i in range(60):
        now = i*.5
        done = locked is not None and now >= locked.start+locked.duration
        if done and locked.target == HOME:
            locked = None
            done = False
        if cost_policy is not None:
            # Match the Chapter 4 one-second policy period. Keep the last
            # weights for both 0.5 s replans and any verified return path.
            if i % 2 == 0:
                jerk = (measured.ego.a-previous_accel)/.5
                game.set_weights(cost_policy(measured, game.model.belief, confirmed_lane, fsm.state, jerk, now))
            previous_accel = measured.ego.a
        if plan_log is not None:
            started = perf_counter_ns()
        decision, plans = game.plan(measured, now, locked, signal_age)
        if plan_log is not None:
            elapsed = (perf_counter_ns()-started)/1e6
            selected = plans.get(decision.maneuver)
            plan_log.append((now, game.model.belief, game.support, decision.maneuver.name,
                             selected.order if selected else 0,
                             selected.path.start if selected else None, elapsed))
        if not i:
            first = decision.maneuver.name
        cmd = fsm.update(decision, .5, lane_change_complete=done)
        # The observation precedes this cycle's completion event, as in Corridor.cycle.
        if done:
            confirmed_lane = int(locked.target == TARGET)
        if events is not None:
            events.append(dict(t=now,y=rows[-1][4],state=cmd.state.value,reason=cmd.reason,
                               candidates=','.join(m.name for m in plans),abort=cmd.abort))
        if cmd.trigger:
            locked = plans[cmd.trigger].path
        if cmd.abort:
            aborts += 1
            # A three-second reversal can still enter the target lane from
            # the last pre-entry sample. Preserve y, vy and ay while stopping
            # lateral progress earlier, then verify the return in the same QP.
            locked = replace(locked.returning(now), duration=2.25)
            _, plans = game.plan(measured, now, locked)
        plan = plans.get(Maneuver.LEFT if locked and locked.target == TARGET and not done else Maneuver.KEEP)
        if events is not None:
            events[-1]['path_verified'] = plan is not None
        if plan is None:
            status = "no_verified_path"
            break
        signaling = cmd.state in (LaneChangeState.PREPARATION, LaneChangeState.EXECUTION)
        if not signaling:
            signal_age = 0.
        a = float(plan.u[0])
        for j in range(10):
            t = now+j*DT
            e, r, f, c = scene
            y = plan.path.at(t)[0] if plant is None else rows[-1][4]
            if experiment is None:
                ra = driver(scene, y, signal_age, style, free)
                applied = a
            else:
                ra = experiment.rear(scene, y, signal_age, style, free)
                applied = experiment.actuate(a)
            dt = DT
            if plant is None:
                if advance(e, applied, dt).s >= ROAD:
                    left = ROAD-e.s
                    dt = 2*left/(e.v+sqrt(max(0., e.v**2+2*applied*left)))
                    status = "finished"
                ca = experiment.current_action(t) if experiment is not None else 0.
                scene = Scene(advance(e, applied, dt), advance(r, ra, dt), advance(f, 0., dt), advance(c, ca, dt))
                rows.append(sample(t+dt, scene, plan.path))
            else:
                # External physics runs on complete ticks. Use feedback, including
                # lateral intrusion, for the driver and the next planning cycle.
                scene, row = plant.step(t, applied, ra, plan.path)
                rows.append(row)
                if scene.ego.s >= ROAD:
                    status = "finished"
            signal_age = signal_age+dt if signaling else 0.
            if order == "none" and rows[-1][4] >= (HOME+TARGET)/2:
                order = "before" if scene.ego.s > scene.adjacent.s else "after"
            if status == "finished":
                break
            if experiment is not None and experiment.config.fast_sampling and j < 9:
                experiment.observe(t+dt, scene)
        if status == "finished":
            break
        measured = scene if experiment is None else experiment.observe(now+.5, scene)
        if locked is None:
            game.model.observe(now+.5, measured)
    check = measure(rows, subdivisions=12)
    last = rows[-1]
    dt = np.diff(np.array(rows)[:, 0])
    braking = np.minimum(0., np.array(rows)[1:, 8])
    jerk = np.diff(np.array(rows)[1::10, 3], prepend=0.)/.5
    return dict(method=method, status=status, first=first, order=order, aborts=aborts,
                completed=bool(abs(last[4]-TARGET) < (1e-6 if plant is None else plant.center_tolerance)),
                time=last[0], speed=last[1]/last[0] if last[0] else None,
                gap=check.gap, ttc=check.ttc, safe=check.safe, collision=check.collision,
                headway0=initial.mean, support0=len(initial_support.weights),
                max_shift=game.model.max_shift, rear_min_accel=braking.min(initial=0.),
                braking=dt @ (braking**2), jerk=np.sqrt(np.mean(jerk**2)) if len(jerk) else None), rows
