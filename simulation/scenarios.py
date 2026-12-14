"""Small, explicit scenes used as regression specifications."""

from dataclasses import dataclass

from core.types import LaneSnapshot, Maneuver, SceneSnapshot, VehicleState


@dataclass(frozen=True)
class Scenario:
    name: str
    scene: SceneSnapshot
    expected: Maneuver
    description: str


def _vehicle(s: float, speed: float, vehicle_id: str) -> VehicleState:
    return VehicleState(s=s, speed=speed, vehicle_id=vehicle_id)


def validation_scenarios() -> tuple[Scenario, ...]:
    ego = _vehicle(100.0, 25.0, "ego")
    empty = LaneSnapshot(available=True)
    unavailable = LaneSnapshot.unavailable()
    return (
        Scenario(
            "clear_road",
            SceneSnapshot(ego, empty, empty, empty),
            Maneuver.KEEP,
            "No benefit justifies a lane change.",
        ),
        Scenario(
            "blocked_free_left",
            SceneSnapshot(
                ego,
                empty,
                LaneSnapshot(True, front=_vehicle(122.0, 14.0, "slow-front")),
                LaneSnapshot(True, front=_vehicle(118.0, 15.0, "right-front")),
            ),
            Maneuver.LEFT,
            "A slower leader blocks the current lane while the left lane is empty.",
        ),
        Scenario(
            "fast_rear_left",
            SceneSnapshot(
                ego,
                LaneSnapshot(True, rear=_vehicle(82.0, 34.0, "fast-rear")),
                LaneSnapshot(True, front=_vehicle(166.0, 18.0, "front")),
                unavailable,
            ),
            Maneuver.KEEP,
            "A rapidly closing rear vehicle makes the left lane unsafe.",
        ),
        Scenario(
            "cooperative_rear_left",
            SceneSnapshot(
                ego,
                LaneSnapshot(True, rear=_vehicle(55.0, 23.0, "distant-rear")),
                LaneSnapshot(True, front=_vehicle(121.0, 14.0, "slow-front")),
                unavailable,
            ),
            Maneuver.LEFT,
            "A distant follower can safely yield in the target lane.",
        ),
        Scenario(
            "adjacent_unavailable",
            SceneSnapshot(
                ego,
                unavailable,
                LaneSnapshot(True, front=_vehicle(166.0, 18.0, "front")),
                unavailable,
            ),
            Maneuver.KEEP,
            "Road boundaries are hard constraints.",
        ),
        Scenario(
            "boxed_in_emergency",
            SceneSnapshot(
                ego,
                LaneSnapshot(True, rear=_vehicle(82.0, 34.0, "fast-rear")),
                LaneSnapshot(True, front=_vehicle(125.0, 18.0, "close-front")),
                unavailable,
            ),
            Maneuver.KEEP,
            "No candidate is feasible, so the solver keeps lane and requests emergency braking.",
        ),
    )
