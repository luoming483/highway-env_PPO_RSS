"""Longitudinal RSS-style safety distances used as hard constraints."""

from .config import GameConfig


def front_safe_distance(ego_speed: float, front_speed: float, cfg: GameConfig) -> float:
    response_speed = ego_speed + cfg.ego_max_accel * cfg.response_time
    distance = (
        ego_speed * cfg.response_time
        + 0.5 * cfg.ego_max_accel * cfg.response_time**2
        + response_speed**2 / (2.0 * cfg.ego_comfort_brake)
        - front_speed**2 / (2.0 * cfg.other_comfort_brake)
    )
    return max(cfg.minimum_gap, distance)


def rear_safe_distance(ego_speed: float, rear_speed: float, cfg: GameConfig) -> float:
    response_speed = rear_speed + cfg.other_max_accel * cfg.response_time
    distance = (
        rear_speed * cfg.response_time
        + 0.5 * cfg.other_max_accel * cfg.response_time**2
        + response_speed**2 / (2.0 * cfg.other_comfort_brake)
        - ego_speed**2 / (2.0 * cfg.ego_comfort_brake)
    )
    return max(cfg.minimum_gap, distance)


def normalized_margin(gap: float, required: float) -> float:
    return (gap - required) / max(required, 1e-9)
