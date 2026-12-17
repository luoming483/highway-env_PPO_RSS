"""Thin highway-env adapter for the platform-neutral game core."""

from copy import copy
from dataclasses import asdict, replace
from math import inf
from typing import Any

from core import (
    GameDecision,
    GameRlLongitudinalFusion,
    LaneChangeState,
    LaneChangeFsm,
    LaneSnapshot,
    Maneuver,
    ResidualAction,
    SceneSnapshot,
    StackelbergLaneChange,
    VehicleState,
)
from core.fsm import FsmOutput


def _lane_exists(road: Any, lane_index: tuple[Any, Any, int]) -> bool:
    start, end, lane_id = lane_index
    graph = road.network.graph
    return start in graph and end in graph[start] and 0 <= lane_id < len(graph[start][end])


def integrate_speed_reference(
    previous_reference: float,
    target_accel: float,
    dt: float,
    speed_limit: float,
) -> float:
    """Advance a persistent speed reference with a bounded acceleration command."""

    return max(0.0, min(speed_limit, previous_reference + target_accel * dt))


def _vehicle_state(road: Any, lane_index: tuple[Any, Any, int], vehicle: Any) -> VehicleState:
    lane = road.network.get_lane(lane_index)
    s, d = lane.local_coordinates(vehicle.position)
    action = getattr(vehicle, "action", {}) or {}
    accel = float(action.get("acceleration", getattr(vehicle, "acceleration", 0.0)))
    length = float(getattr(vehicle, "LENGTH", getattr(vehicle, "length", 4.8)))
    return VehicleState(
        s=float(s),
        d=float(d),
        speed=float(vehicle.speed),
        accel=accel,
        length=length,
        vehicle_id=id(vehicle),
    )


def _lane_snapshot(road: Any, ego: Any, lane_index: tuple[Any, Any, int]) -> LaneSnapshot:
    if not _lane_exists(road, lane_index):
        return LaneSnapshot.unavailable()
    front, rear = road.neighbour_vehicles(ego, lane_index)
    return LaneSnapshot(
        available=True,
        front=_vehicle_state(road, lane_index, front) if front is not None else None,
        rear=_vehicle_state(road, lane_index, rear) if rear is not None else None,
    )


def build_scene(env: Any) -> SceneSnapshot:
    """Translate current highway-env state into the stable core boundary."""
    base = env.unwrapped
    ego = base.vehicle
    road = base.road
    start, end, lane_id = ego.lane_index
    current_index = (start, end, lane_id)
    return SceneSnapshot(
        ego=_vehicle_state(road, current_index, ego),
        left=_lane_snapshot(road, ego, (start, end, lane_id - 1)),
        current=_lane_snapshot(road, ego, current_index),
        right=_lane_snapshot(road, ego, (start, end, lane_id + 1)),
        timestamp=float(getattr(base, "time", 0.0)),
        data_quality=1.0,
    )


class HighwayGamePolicy:
    """Stateful game/FSM policy producing highway-env DiscreteMetaAction IDs."""

    def __init__(
        self,
        solver: StackelbergLaneChange | None = None,
        fsm: LaneChangeFsm | None = None,
        longitudinal_fusion: GameRlLongitudinalFusion | None = None,
        continuous_speed_reference: bool = True,
        comfort_jerk_trigger: float = 1.5,
    ) -> None:
        self.solver = solver or StackelbergLaneChange()
        self.fsm = fsm or LaneChangeFsm()
        self.longitudinal_fusion = longitudinal_fusion or GameRlLongitudinalFusion()
        self.continuous_speed_reference = continuous_speed_reference
        self.comfort_jerk_trigger = comfort_jerk_trigger
        self._origin_lane: int | None = None
        self.last_info: dict[str, Any] = {}

    def residual_eligibility(
        self,
        scene: SceneSnapshot,
        decision: Any,
        maneuver: Maneuver,
        dt: float,
    ) -> tuple[bool, bool, float]:
        """Return slower/faster eligibility and nominal planned jerk."""

        nominal = decision.nominal_acceleration(maneuver)
        safe = decision.safe_accelerations(maneuver)
        nominal_jerk = abs(nominal - scene.ego.accel) / max(dt, 1.0e-9)
        allow_slower = (
            nominal >= 0.0
            and (nominal_jerk > self.comfort_jerk_trigger or maneuver != Maneuver.KEEP)
            and any(acceleration < nominal - 1.0e-9 for acceleration in safe)
        )
        allow_faster = (
            maneuver == Maneuver.KEEP
            and scene.ego.speed < self.solver.config.desired_speed
            and any(acceleration > nominal + 1.0e-9 for acceleration in safe)
        )
        return allow_slower, allow_faster, nominal_jerk

    def reset(self) -> None:
        if hasattr(self.solver, "reset"):
            self.solver.reset()
        self.fsm.reset()
        self.longitudinal_fusion.reset()
        self._origin_lane = None
        self.last_info = {}

    def execution_plan(
        self, decision: GameDecision, current_lane: int, dt: float, *, preview: bool = False
    ) -> tuple[FsmOutput, Maneuver, GameDecision]:
        """Preview the same FSM transition for PPO without advancing its timers."""
        fsm = copy(self.fsm) if preview else self.fsm
        complete = self._origin_lane is not None and current_lane != self._origin_lane
        command = fsm.update(decision, dt, lane_change_complete=complete)
        if command.trigger is not None:
            active = command.trigger
        elif command.state == LaneChangeState.EXECUTION:
            active = command.locked_maneuver
        else:
            # Preparation also locks an intent, but the car is still keeping lane.
            active = Maneuver.KEEP

        if active != Maneuver.KEEP and (command.trigger is not None or current_lane == self._origin_lane):
            # Restrict the entire grid so the jerk limiter cannot leave the intersection.
            keep = set(decision.safe_accelerations(Maneuver.KEEP))
            shared = tuple(
                score for score in decision.candidates.get(active, ())
                if score.safe and score.ego_accel in keep
            )
            if shared:
                decision = replace(decision, candidates={**decision.candidates, active: shared})
        return command, active, decision

    def act(
        self,
        env: Any,
        dt: float | None = None,
        residual_action: ResidualAction | int = ResidualAction.NEUTRAL,
        safety_projection: bool = True,
    ) -> int:
        base = env.unwrapped
        if dt is None:
            dt = 1.0 / float(base.config.get("policy_frequency", 1.0))
        scene = build_scene(env)
        decision = self.solver.solve(scene)
        current_lane = int(base.vehicle.lane_index[2])
        command, active_maneuver, plan = self.execution_plan(decision, current_lane, dt)
        actions = base.action_type.actions_indexes
        requested_residual = ResidualAction(int(residual_action))
        allow_slower, allow_faster, nominal_planned_jerk = self.residual_eligibility(
            scene, plan, active_maneuver, dt
        )
        effective_residual = requested_residual
        gate_reason = "eligible"
        if requested_residual == ResidualAction.SLOWER and not allow_slower:
            effective_residual = ResidualAction.NEUTRAL
            gate_reason = "slower_not_in_comfort_context"
        elif requested_residual == ResidualAction.FASTER and not allow_faster:
            effective_residual = ResidualAction.NEUTRAL
            gate_reason = "faster_not_safe_or_below_target"

        longitudinal = self.longitudinal_fusion.select(
            plan,
            effective_residual,
            maneuver=active_maneuver,
            dt=dt,
            observed_accel=scene.ego.accel,
            safety_projection=safety_projection,
        )

        speed_reference = float(getattr(base.vehicle, "target_speed", scene.ego.speed))
        if self.continuous_speed_reference:
            # Treat the selected acceleration as the derivative of the existing
            # speed reference.  Rebuilding the reference from the measured speed
            # at every policy step made a one-step RL correction disappear on
            # the following neutral action and excited the low-level controller.
            speed_reference = integrate_speed_reference(
                speed_reference,
                longitudinal.target_accel,
                dt,
                self.solver.config.speed_limit,
            )
            # MDPVehicle normally snaps FASTER/SLOWER to a coarse speed grid.
            # Setting the reference directly keeps lateral meta-actions while
            # allowing the longitudinal residual to remain physically small.
            base.vehicle.target_speed = speed_reference

        if command.trigger is not None:
            self._origin_lane = current_lane
            name = "LANE_LEFT" if command.trigger == Maneuver.LEFT else "LANE_RIGHT"
            action = actions[name]
        elif command.abort:
            action = actions["IDLE"] if self.continuous_speed_reference else actions["SLOWER"]
            lane = getattr(base.vehicle, "lane_index", None)
            if (
                self._origin_lane is not None
                and hasattr(base.vehicle, "target_lane_index")
                and isinstance(lane, tuple)
                and len(lane) == 3
            ):
                base.vehicle.target_lane_index = (lane[0], lane[1], self._origin_lane)
            self._origin_lane = None
        elif self._origin_lane is not None and current_lane != self._origin_lane:
            action = actions["IDLE"]
            self._origin_lane = None
        elif self.continuous_speed_reference:
            action = actions["IDLE"]
        elif longitudinal.target_accel > 0.5:
            action = actions["FASTER"]
        elif longitudinal.target_accel < -0.5:
            action = actions["SLOWER"]
        else:
            action = actions["IDLE"]

        selected_score = decision.scores.get(decision.maneuver)
        executed_score = decision.scores.get(active_maneuver) or selected_score
        self.last_info = {
            "executed_maneuver": active_maneuver.name,
            "executed_min_predicted_ttc": executed_score.min_ttc if executed_score else inf,
            "game_maneuver": decision.maneuver.name,
            "game_target_accel": decision.target_accel,
            "safe_accelerations": list(longitudinal.safe_accelerations),
            "rl_residual_action": requested_residual.name,
            "rl_effective_residual_action": effective_residual.name,
            "residual_gate_intervened": effective_residual != requested_residual,
            "residual_gate_reason": gate_reason,
            "residual_allow_slower": allow_slower,
            "residual_allow_faster": allow_faster,
            "nominal_planned_jerk": nominal_planned_jerk,
            "rl_requested_accel": longitudinal.requested_accel,
            "fused_target_accel": longitudinal.target_accel,
            "longitudinal_speed_reference": speed_reference,
            "longitudinal_safety_intervened": longitudinal.safety_intervened,
            "longitudinal_jerk_intervened": longitudinal.jerk_intervened,
            "longitudinal_safety_overrode_jerk": longitudinal.safety_overrode_jerk,
            "longitudinal_fusion_reason": longitudinal.reason,
            "game_confidence": decision.confidence,
            "game_improvement": decision.improvement,
            "game_safe": decision.safe,
            "game_reason": decision.reason,
            "fsm_state": command.state.value,
            "fsm_reason": command.reason,
            "min_predicted_ttc": selected_score.min_ttc if selected_score else inf,
            "scores": {maneuver.name: asdict(score) for maneuver, score in decision.scores.items()},
            "candidate_scores": {
                maneuver.name: [asdict(score) for score in scores]
                for maneuver, scores in decision.candidates.items()
            },
        }
        return action
