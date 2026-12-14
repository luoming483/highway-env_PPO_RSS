"""Configuration for the platform-neutral game solver and execution FSM."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GameConfig:
    horizon: float = 4.0
    dt: float = 0.25
    response_time: float = 0.6
    desired_speed: float = 25.0
    speed_limit: float = 35.0
    ego_accelerations: tuple[float, ...] = (-3.0, -1.5, 0.0, 1.0, 2.0)
    follower_accelerations: tuple[float, ...] = (-4.0, -2.0, 0.0, 1.0)
    ego_comfort_brake: float = 4.0
    ego_max_accel: float = 2.0
    other_comfort_brake: float = 4.0
    other_max_accel: float = 2.0
    minimum_gap: float = 5.0
    minimum_ttc: float = 3.0
    collision_gap: float = 0.5
    hard_safety_ratio: float = 1.0
    weight_safety: float = 7.0
    weight_efficiency: float = 2.5
    weight_comfort: float = 0.35
    weight_lane_change: float = 0.35
    follower_weight_safety: float = 8.0
    follower_weight_efficiency: float = 1.0
    follower_weight_comfort: float = 0.25

    def __post_init__(self) -> None:
        if self.horizon <= 0 or self.dt <= 0 or self.response_time < 0:
            raise ValueError("Time parameters must be positive (response_time may be zero).")
        if self.minimum_gap <= 0 or self.minimum_ttc <= 0:
            raise ValueError("Safety thresholds must be positive.")
        if self.speed_limit <= 0 or self.desired_speed < 0:
            raise ValueError("Speed parameters must be non-negative and speed_limit positive.")
        if self.collision_gap < 0 or not 0.0 < self.hard_safety_ratio <= 1.0:
            raise ValueError("Safety gap parameters are invalid.")
        if not self.ego_accelerations or not self.follower_accelerations:
            raise ValueError("Acceleration candidate sets cannot be empty.")
        weights = (
            self.weight_safety,
            self.weight_efficiency,
            self.weight_comfort,
            self.weight_lane_change,
            self.follower_weight_safety,
            self.follower_weight_efficiency,
            self.follower_weight_comfort,
        )
        if any(weight < 0.0 for weight in weights):
            raise ValueError("Cost weights cannot be negative.")


@dataclass(frozen=True)
class FsmConfig:
    preparation_time: float = 0.5
    execution_timeout: float = 4.0
    cooldown_time: float = 2.0
    unsafe_confirmation_time: float = 0.5
    minimum_confidence: float = 0.45
    minimum_improvement: float = 0.15

    def __post_init__(self) -> None:
        if min(
            self.preparation_time,
            self.execution_timeout,
            self.cooldown_time,
            self.unsafe_confirmation_time,
        ) < 0:
            raise ValueError("FSM durations cannot be negative.")
