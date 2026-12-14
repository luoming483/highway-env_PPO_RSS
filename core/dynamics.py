"""Small deterministic longitudinal prediction model."""


def propagate(s: float, speed: float, accel: float, dt: float, speed_limit: float) -> tuple[float, float]:
    """Propagate constant acceleration without allowing reverse motion."""
    if dt < 0:
        raise ValueError("dt cannot be negative")
    if accel < 0 and speed + accel * dt < 0:
        stop_time = -speed / accel
        return s + speed * stop_time + 0.5 * accel * stop_time**2, 0.0
    if speed >= speed_limit and accel >= 0:
        return s + speed_limit * dt, speed_limit
    if accel > 0 and speed < speed_limit < speed + accel * dt:
        accel_time = (speed_limit - speed) / accel
        cruise_time = dt - accel_time
        distance = speed * accel_time + 0.5 * accel * accel_time**2 + speed_limit * cruise_time
        return s + distance, speed_limit
    new_speed = min(max(speed + accel * dt, 0.0), speed_limit)
    effective_accel = (new_speed - speed) / dt if dt else 0.0
    return s + speed * dt + 0.5 * effective_accel * dt**2, new_speed


def ttc(gap: float, closing_speed: float) -> float:
    if gap <= 0.0:
        return 0.0
    return gap / closing_speed if closing_speed > 1e-9 else float("inf")
