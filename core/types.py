"""Typed boundary objects shared by solvers and simulator adapters."""

from dataclasses import dataclass, field
from enum import IntEnum
from math import inf


class Maneuver(IntEnum):
    """Lane direction in road coordinates: lower lane index is left."""

    LEFT = -1
    KEEP = 0
    RIGHT = 1


@dataclass(frozen=True)
class VehicleState:
    s: float
    speed: float
    accel: float = 0.0
    d: float = 0.0
    length: float = 4.8
    vehicle_id: object | None = None


@dataclass(frozen=True)
class LaneSnapshot:
    available: bool
    front: VehicleState | None = None
    rear: VehicleState | None = None

    @classmethod
    def unavailable(cls) -> "LaneSnapshot":
        return cls(available=False)


@dataclass(frozen=True)
class SceneSnapshot:
    ego: VehicleState
    left: LaneSnapshot
    current: LaneSnapshot
    right: LaneSnapshot
    timestamp: float = 0.0
    data_quality: float = 1.0

    def lane(self, maneuver: Maneuver) -> LaneSnapshot:
        return {
            Maneuver.LEFT: self.left,
            Maneuver.KEEP: self.current,
            Maneuver.RIGHT: self.right,
        }[maneuver]


@dataclass(frozen=True)
class CandidateScore:
    maneuver: Maneuver
    ego_accel: float
    follower_accel: float
    total_cost: float
    safety_cost: float
    efficiency_cost: float
    comfort_cost: float
    safe: bool
    min_front_gap: float = inf
    min_rear_gap: float = inf
    min_ttc: float = inf


@dataclass(frozen=True)
class GameDecision:
    maneuver: Maneuver
    target_accel: float
    confidence: float
    improvement: float
    safe: bool
    reason: str
    scores: dict[Maneuver, CandidateScore] = field(default_factory=dict)
    candidates: dict[Maneuver, tuple[CandidateScore, ...]] = field(default_factory=dict)

    def is_safe(self, maneuver: Maneuver) -> bool:
        score = self.scores.get(maneuver)
        return bool(score and score.safe)

    def acceleration_candidates(self, maneuver: Maneuver | None = None) -> tuple[float, ...]:
        """Return every evaluated ego acceleration for one maneuver."""
        selected = self.maneuver if maneuver is None else maneuver
        return tuple(score.ego_accel for score in self.candidates.get(selected, ()))

    def safe_accelerations(self, maneuver: Maneuver | None = None) -> tuple[float, ...]:
        """Return the evaluated accelerations that passed the hard safety checks."""
        selected = self.maneuver if maneuver is None else maneuver
        return tuple(
            score.ego_accel
            for score in self.candidates.get(selected, ())
            if score.safe
        )

    def nominal_acceleration(self, maneuver: Maneuver | None = None) -> float:
        """Return the game-optimal acceleration for a maneuver when available."""
        selected = self.maneuver if maneuver is None else maneuver
        score = self.scores.get(selected)
        return score.ego_accel if score is not None else self.target_accel
