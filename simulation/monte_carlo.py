"""Dependency-free randomized invariant checks for the game solver."""

from dataclasses import dataclass
from math import isfinite
from random import Random

from core.game import StackelbergLaneChange
from core.types import LaneSnapshot, Maneuver, SceneSnapshot, VehicleState


@dataclass(frozen=True)
class MonteCarloResult:
    samples: int
    unavailable_lane_violations: int
    unsafe_selection_violations: int
    nonfinite_costs: int

    @property
    def passed(self) -> bool:
        return not (self.unavailable_lane_violations or self.unsafe_selection_violations or self.nonfinite_costs)


def _random_lane(rng: Random, ego_s: float, available: bool = True) -> LaneSnapshot:
    if not available:
        return LaneSnapshot.unavailable()
    front = None
    rear = None
    if rng.random() < 0.75:
        front = VehicleState(ego_s + rng.uniform(8.0, 100.0), rng.uniform(8.0, 35.0))
    if rng.random() < 0.65:
        rear = VehicleState(ego_s - rng.uniform(8.0, 100.0), rng.uniform(8.0, 35.0))
    return LaneSnapshot(True, front, rear)


def run_monte_carlo(samples: int = 1000, seed: int = 2026) -> MonteCarloResult:
    rng = Random(seed)
    solver = StackelbergLaneChange()
    unavailable_violations = 0
    unsafe_violations = 0
    nonfinite = 0
    for _ in range(samples):
        ego = VehicleState(100.0, rng.uniform(10.0, 33.0))
        scene = SceneSnapshot(
            ego=ego,
            left=_random_lane(rng, ego.s, rng.random() > 0.2),
            current=_random_lane(rng, ego.s, True),
            right=_random_lane(rng, ego.s, rng.random() > 0.2),
        )
        decision = solver.solve(scene)
        if not scene.lane(decision.maneuver).available:
            unavailable_violations += 1
        if decision.maneuver != Maneuver.KEEP and not decision.is_safe(decision.maneuver):
            unsafe_violations += 1
        if any(not isfinite(score.total_cost) for score in decision.scores.values()):
            nonfinite += 1
    return MonteCarloResult(samples, unavailable_violations, unsafe_violations, nonfinite)
