"""Fuse a game-theoretic nominal acceleration with a bounded RL residual.

The RL policy never receives lateral authority. It asks for a slower, neutral,
or faster longitudinal candidate. The command is then projected onto the
acceleration candidates that the game solver marked safe for the active
maneuver. Safety takes precedence over the jerk preference.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from .types import GameDecision, Maneuver


class ResidualAction(IntEnum):
    SLOWER = -1
    NEUTRAL = 0
    FASTER = 1


@dataclass(frozen=True)
class LongitudinalFusionConfig:
    max_jerk: float = 3.0

    def __post_init__(self) -> None:
        if self.max_jerk <= 0.0:
            raise ValueError("max_jerk must be positive")


@dataclass(frozen=True)
class LongitudinalCommand:
    maneuver: Maneuver
    residual_action: ResidualAction
    nominal_accel: float
    requested_accel: float
    target_accel: float
    candidate_accelerations: tuple[float, ...]
    safe_accelerations: tuple[float, ...]
    safety_intervened: bool
    jerk_intervened: bool
    safety_overrode_jerk: bool
    reason: str


def _nearest(values: tuple[float, ...], target: float) -> float:
    # Prefer stronger braking when two candidates are equally distant.
    return min(values, key=lambda value: (abs(value - target), value))


class GameRlLongitudinalFusion:
    """Stateful longitudinal selector with safe-candidate projection."""

    def __init__(self, config: LongitudinalFusionConfig | None = None) -> None:
        self.config = config or LongitudinalFusionConfig()
        self._previous_accel: float | None = None

    def reset(self, acceleration: float | None = None) -> None:
        self._previous_accel = acceleration

    def select(
        self,
        decision: GameDecision,
        residual_action: ResidualAction | int = ResidualAction.NEUTRAL,
        *,
        maneuver: Maneuver | None = None,
        dt: float = 0.0,
        observed_accel: float | None = None,
        safety_projection: bool = True,
    ) -> LongitudinalCommand:
        if dt < 0.0:
            raise ValueError("dt cannot be negative")
        action = ResidualAction(int(residual_action))
        selected_maneuver = decision.maneuver if maneuver is None else maneuver
        nominal = decision.nominal_acceleration(selected_maneuver)
        candidates = tuple(sorted(set(decision.acceleration_candidates(selected_maneuver))))
        safe = tuple(sorted(set(decision.safe_accelerations(selected_maneuver))))

        if not candidates:
            target = decision.target_accel
            self._previous_accel = target
            return LongitudinalCommand(
                maneuver=selected_maneuver,
                residual_action=action,
                nominal_accel=nominal,
                requested_accel=target,
                target_accel=target,
                candidate_accelerations=(),
                safe_accelerations=(),
                safety_intervened=True,
                jerk_intervened=False,
                safety_overrode_jerk=False,
                reason="no_candidates_game_fallback",
            )

        nominal_index = min(
            range(len(candidates)),
            key=lambda index: (abs(candidates[index] - nominal), candidates[index]),
        )
        requested_index = max(0, min(len(candidates) - 1, nominal_index + int(action)))
        requested = candidates[requested_index]

        projection_set = safe if safety_projection else candidates
        if not projection_set:
            target = min(candidates)
            self._previous_accel = target
            return LongitudinalCommand(
                maneuver=selected_maneuver,
                residual_action=action,
                nominal_accel=nominal,
                requested_accel=requested,
                target_accel=target,
                candidate_accelerations=candidates,
                safe_accelerations=safe,
                safety_intervened=True,
                jerk_intervened=False,
                safety_overrode_jerk=False,
                reason="no_safe_candidate_emergency_brake",
            )

        projected = _nearest(projection_set, requested)
        safety_intervened = safety_projection and projected != requested
        previous = self._previous_accel
        if previous is None:
            previous = observed_accel

        jerk_intervened = False
        safety_overrode_jerk = False
        target = projected
        if previous is not None and dt > 0.0:
            maximum_delta = self.config.max_jerk * dt
            jerk_compatible = tuple(
                value for value in projection_set if abs(value - previous) <= maximum_delta + 1.0e-9
            )
            if jerk_compatible:
                limited = _nearest(jerk_compatible, projected)
                jerk_intervened = limited != projected
                target = limited
            elif abs(projected - previous) > maximum_delta + 1.0e-9:
                # Never leave the game-certified set merely to meet comfort.
                safety_overrode_jerk = True

        self._previous_accel = target
        reasons = []
        if safety_intervened:
            reasons.append("safety_projection")
        if jerk_intervened:
            reasons.append("jerk_limit")
        if safety_overrode_jerk:
            reasons.append("safety_overrode_jerk")
        if not reasons:
            reasons.append("residual_candidate_accepted")
        return LongitudinalCommand(
            maneuver=selected_maneuver,
            residual_action=action,
            nominal_accel=nominal,
            requested_accel=requested,
            target_accel=target,
            candidate_accelerations=candidates,
            safe_accelerations=safe,
            safety_intervened=safety_intervened,
            jerk_intervened=jerk_intervened,
            safety_overrode_jerk=safety_overrode_jerk,
            reason="+".join(reasons),
        )
