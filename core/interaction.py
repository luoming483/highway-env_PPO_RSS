"""Optional response ablations within the same Stackelberg candidate search."""
from dataclasses import replace
from math import isfinite

from .behavior import Belief, Following, idm, infer
from .dynamics import propagate
from .game import StackelbergLaneChange
from .types import CandidateScore, LaneSnapshot, Maneuver, SceneSnapshot, VehicleState

MODES = ("cv", "history_idm", "conditional_idm", "fixed_game", "prior_game", "posterior_game")


def following(rear: VehicleState, front: VehicleState) -> Following | None:
    gap = front.s - rear.s - (front.length + rear.length) / 2
    if gap <= 0 or gap > 120 or min(rear.speed, front.speed) < 0:
        return None
    return Following(rear.speed, front.speed, gap)


class RearTracker:
    """Retain only uninterrupted observations of the same following pair."""

    def __init__(self, prior: Belief, sigma: float):
        self.prior = prior
        self.sigma = sigma
        self.tracks = {}

    def update(self, scene: SceneSnapshot) -> dict[Maneuver, Belief]:
        current = {}
        beliefs = {}
        for direction in (Maneuver.LEFT, Maneuver.RIGHT):
            lane = scene.lane(direction)
            rear, front = lane.rear, lane.front
            if not lane.available or rear is None or front is None:
                continue
            key = (rear.vehicle_id, front.vehicle_id)
            state = following(rear, front)
            if state is None or None in key or not isfinite(scene.timestamp):
                continue
            track = self.tracks.get(key, [])
            if track and scene.timestamp == track[-1][0]:
                track = track[:-1]
            if track and not 0 < scene.timestamp - track[-1][0] <= 0.75:
                track = []
            track = [(t, s) for t, s in track if scene.timestamp - t <= 5.01]
            track.append((scene.timestamp, state))
            current[key] = track
            history = [(a, (b.speed - a.speed) / (tb - ta))
                       for (ta, a), (tb, b) in zip(track, track[1:])]
            beliefs[direction] = infer(history, self.prior, self.sigma)
        self.tracks = current
        return beliefs


class InteractionGame(StackelbergLaneChange):
    """The selected model predicts rear acceleration only. The leader still decides."""

    def __init__(self, mode: str, prior: Belief, sigma: float, config=None):
        super().__init__(config)
        if mode not in MODES:
            raise ValueError(f"Unknown response model {mode}")
        self.mode = mode
        self.tracker = RearTracker(prior, sigma)
        self.beliefs = {}

    def reset(self):
        self.tracker.tracks.clear()
        self.beliefs = {}

    def solve(self, scene):
        self.beliefs = self.tracker.update(scene)
        return super().solve(scene)

    def _response(self, ego, lane: LaneSnapshot, ego_accel, h):
        rear = lane.rear
        cfg = self.config
        if self.mode == "cv":
            return 0.
        if self.mode == "history_idm":
            state = following(rear, lane.front) if lane.front else None
            return idm(state, h) if state else 0.
        if self.mode == "conditional_idm":
            # Approximate the response by a constant command at the reaction time.
            delay = cfg.response_time
            s, v = propagate(ego.s, ego.speed, ego_accel, delay, cfg.speed_limit)
            gap = s - rear.s - rear.speed * delay - 0.5 * (ego.length + rear.length)
            return idm(Following(rear.speed, v, max(gap, .01)), h)
        return min(cfg.follower_accelerations, key=lambda a: (
            self._follower_cost(ego, rear, ego_accel, a, h), abs(a), a))

    def _score_leader(self, ego, lane, maneuver, ego_accel):
        if maneuver == Maneuver.KEEP or lane.rear is None:
            return super()._score_leader(ego, lane, maneuver, ego_accel)
        belief = self.beliefs.get(maneuver, self.tracker.prior)
        mass = self.responses(ego, lane, ego_accel, belief)
        scores = [(self._joint_cost(ego, lane, maneuver, ego_accel, a), p) for a, p in mass.items()]
        return combine(scores)

    def responses(self, ego, lane, ego_accel, belief):
        """Distribution over rear commands, also used for observed cut-in evaluation."""
        prior = self.tracker.prior
        if self.mode == "prior_game":
            belief = prior
        elif self.mode in ("fixed_game", "cv"):
            belief = Belief((prior.mean,), (1.,))
        mass = {}
        for h, p in belief.items():
            if p > 0:
                a = self._response(ego, lane, ego_accel, h)
                mass[a] = mass.get(a, 0.) + p
        return mass


def combine(scores: list[tuple[CandidateScore, float]]) -> CandidateScore:
    """Expected cost, with the original hard checks required under each response."""
    first = scores[0][0]
    if len(scores) == 1:
        return first
    return replace(first,
                   follower_accel=sum(s.follower_accel * p for s, p in scores),
                   total_cost=sum(s.total_cost * p for s, p in scores),
                   safety_cost=sum(s.safety_cost * p for s, p in scores),
                   safe=all(s.safe for s, _ in scores),
                   min_rear_gap=min(s.min_rear_gap for s, _ in scores),
                   min_ttc=min(s.min_ttc for s, _ in scores))
