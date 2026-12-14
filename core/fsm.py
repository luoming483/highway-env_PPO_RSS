"""Temporal governance for executing game-theoretic lane-change intent."""

from dataclasses import dataclass
from enum import Enum

from .config import FsmConfig
from .types import GameDecision, Maneuver


class LaneChangeState(str, Enum):
    LANE_KEEPING = "lane_keeping"
    PREPARATION = "preparation"
    EXECUTION = "execution"
    COOLDOWN = "cooldown"


@dataclass(frozen=True)
class FsmOutput:
    state: LaneChangeState
    locked_maneuver: Maneuver
    trigger: Maneuver | None = None
    abort: bool = False
    reason: str = ""


class LaneChangeFsm:
    def __init__(self, config: FsmConfig | None = None) -> None:
        self.config = config or FsmConfig()
        self.state = LaneChangeState.LANE_KEEPING
        self.locked_maneuver = Maneuver.KEEP
        self._elapsed = 0.0
        self._unsafe_elapsed = 0.0

    def reset(self) -> None:
        self.__init__(self.config)

    def update(self, decision: GameDecision, dt: float, lane_change_complete: bool = False) -> FsmOutput:
        if dt < 0:
            raise ValueError("dt cannot be negative")
        self._elapsed += dt

        if self.state == LaneChangeState.LANE_KEEPING:
            eligible = (
                decision.maneuver != Maneuver.KEEP
                and decision.safe
                and decision.confidence >= self.config.minimum_confidence
                and decision.improvement >= self.config.minimum_improvement
            )
            if eligible:
                self.state = LaneChangeState.PREPARATION
                self.locked_maneuver = decision.maneuver
                self._elapsed = 0.0
                return self._output(reason="intent_accepted")
            return self._output(reason="waiting_for_confident_intent")

        if self.state == LaneChangeState.PREPARATION:
            if decision.maneuver != self.locked_maneuver or not decision.is_safe(self.locked_maneuver):
                self._to_lane_keeping()
                return self._output(reason="preparation_cancelled")
            if self._elapsed >= self.config.preparation_time:
                self.state = LaneChangeState.EXECUTION
                self._elapsed = 0.0
                self._unsafe_elapsed = 0.0
                return self._output(trigger=self.locked_maneuver, reason="lane_change_triggered")
            return self._output(reason="confirming_intent")

        if self.state == LaneChangeState.EXECUTION:
            if lane_change_complete:
                self._to_cooldown()
                return self._output(reason="lane_change_complete")
            if decision.is_safe(self.locked_maneuver):
                self._unsafe_elapsed = 0.0
            else:
                self._unsafe_elapsed += dt
            if self._unsafe_elapsed >= self.config.unsafe_confirmation_time:
                self._to_cooldown()
                return self._output(abort=True, reason="target_lane_became_unsafe")
            if self._elapsed >= self.config.execution_timeout:
                self._to_cooldown()
                return self._output(abort=True, reason="execution_timeout")
            return self._output(reason="executing_locked_maneuver")

        if self._elapsed >= self.config.cooldown_time:
            self._to_lane_keeping()
            return self._output(reason="cooldown_complete")
        return self._output(reason="cooldown")

    def _output(
        self,
        trigger: Maneuver | None = None,
        abort: bool = False,
        reason: str = "",
    ) -> FsmOutput:
        return FsmOutput(self.state, self.locked_maneuver, trigger, abort, reason)

    def _to_lane_keeping(self) -> None:
        self.state = LaneChangeState.LANE_KEEPING
        self.locked_maneuver = Maneuver.KEEP
        self._elapsed = 0.0
        self._unsafe_elapsed = 0.0

    def _to_cooldown(self) -> None:
        self.state = LaneChangeState.COOLDOWN
        self.locked_maneuver = Maneuver.KEEP
        self._elapsed = 0.0
        self._unsafe_elapsed = 0.0
