"""Finite-horizon Stackelberg lane-change optimizer.

The ego vehicle is the leader. For a target lane with a rear vehicle, that
vehicle chooses its best longitudinal response for every ego candidate. The
ego then chooses the lowest-cost feasible leader action.
"""

from math import isfinite

from .config import GameConfig
from .dynamics import propagate, ttc
from .safety import front_safe_distance, rear_safe_distance
from .types import CandidateScore, GameDecision, LaneSnapshot, Maneuver, SceneSnapshot, VehicleState


_MANEUVER_PRIORITY = {Maneuver.KEEP: 0, Maneuver.LEFT: 1, Maneuver.RIGHT: 2}


def _candidate_order(candidate: CandidateScore) -> tuple[float, float, float]:
    """Prefer lower cost, then smaller acceleration magnitude, then braking."""

    return candidate.total_cost, abs(candidate.ego_accel), candidate.ego_accel


class StackelbergLaneChange:
    def __init__(self, config: GameConfig | None = None) -> None:
        self.config = config or GameConfig()

    def solve(self, scene: SceneSnapshot) -> GameDecision:
        scores: dict[Maneuver, CandidateScore] = {}
        candidate_scores: dict[Maneuver, tuple[CandidateScore, ...]] = {}
        for maneuver in Maneuver:
            lane = scene.lane(maneuver)
            if not lane.available:
                continue
            candidates = tuple(
                self._score_leader(scene.ego, lane, maneuver, acceleration)
                for acceleration in self.config.ego_accelerations
            )
            candidate_scores[maneuver] = candidates
            feasible = [candidate for candidate in candidates if candidate.safe]
            scores[maneuver] = min(feasible or candidates, key=_candidate_order)

        return self.select(scores, candidate_scores)

    def select(
        self,
        scores: dict[Maneuver, CandidateScore],
        candidate_scores: dict[Maneuver, tuple[CandidateScore, ...]],
    ) -> GameDecision:
        """Choose among scored actions, including optional trajectory candidates."""
        keep = scores.get(Maneuver.KEEP)
        safe_scores = [score for score in scores.values() if score.safe and isfinite(score.total_cost)]
        if not safe_scores:
            emergency = min(self.config.ego_accelerations)
            return GameDecision(
                maneuver=Maneuver.KEEP,
                target_accel=emergency,
                confidence=1.0,
                improvement=0.0,
                safe=False,
                reason="no_feasible_candidate",
                scores=scores,
                candidates=candidate_scores,
            )

        ordered = sorted(
            safe_scores,
            key=lambda score: (score.total_cost, _MANEUVER_PRIORITY[score.maneuver]),
        )
        best = ordered[0]
        second_cost = ordered[1].total_cost if len(ordered) > 1 else best.total_cost + 1.0
        scale = max(abs(second_cost), abs(best.total_cost), 1.0)
        confidence = max(0.0, min(1.0, (second_cost - best.total_cost) / scale))
        keep_cost = keep.total_cost if keep and keep.safe else best.total_cost + scale
        improvement = max(0.0, keep_cost - best.total_cost) if best.maneuver != Maneuver.KEEP else 0.0
        return GameDecision(
            maneuver=best.maneuver,
            target_accel=best.ego_accel,
            confidence=confidence,
            improvement=improvement,
            safe=True,
            reason="minimum_safe_cost",
            scores=scores,
            candidates=candidate_scores,
        )

    def _score_leader(
        self,
        ego: VehicleState,
        lane: LaneSnapshot,
        maneuver: Maneuver,
        ego_accel: float,
    ) -> CandidateScore:
        follower_accel = 0.0
        if maneuver != Maneuver.KEEP and lane.rear is not None:
            follower_accel = min(
                self.config.follower_accelerations,
                key=lambda accel: (
                    self._follower_cost(ego, lane.rear, ego_accel, accel),
                    abs(accel),
                    accel,
                ),
            )
        return self._joint_cost(ego, lane, maneuver, ego_accel, follower_accel)

    def _follower_cost(
        self,
        ego: VehicleState,
        rear: VehicleState,
        ego_accel: float,
        rear_accel: float,
        preferred_headway: float | None = None,
    ) -> float:
        cfg = self.config
        ego_s, ego_v = ego.s, ego.speed
        rear_s, rear_v = rear.s, rear.speed
        min_time = float("inf")
        max_deficit = 0.0
        collision = 0.0
        preference_cost = 0.0
        for step in range(1 + max(1, round(cfg.horizon / cfg.dt))):
            if step:
                ego_s, ego_v = propagate(ego_s, ego_v, ego_accel, cfg.dt, cfg.speed_limit)
                rear_s, rear_v = propagate(rear_s, rear_v, rear_accel, cfg.dt, cfg.speed_limit)
            gap = ego_s - rear_s - 0.5 * (ego.length + rear.length)
            if preferred_headway is not None and step:
                desired = 2.0 + preferred_headway * rear_v
                preference_cost += (max(0., desired - gap) / desired)**2
            min_time = min(min_time, ttc(gap, rear_v - ego_v))
            required = rear_safe_distance(ego_v, rear_v, cfg)
            max_deficit = max(
                max_deficit,
                max(0.0, required - gap) / max(required, 1.0),
            )
            if gap <= cfg.collision_gap:
                collision = 1_000.0
        ttc_deficit = max(0.0, cfg.minimum_ttc - min_time) / cfg.minimum_ttc
        speed_cost = ((cfg.desired_speed - rear_v) / max(cfg.desired_speed, 1.0)) ** 2
        comfort = (rear_accel / max(cfg.other_comfort_brake, cfg.other_max_accel)) ** 2
        return (
            collision
            + cfg.follower_weight_safety * (max_deficit**2 + ttc_deficit**2)
            + cfg.follower_weight_efficiency * speed_cost
            + cfg.follower_weight_comfort * comfort
            + preference_cost / max(1, round(cfg.horizon / cfg.dt))
        )

    def _joint_cost(
        self,
        ego: VehicleState,
        lane: LaneSnapshot,
        maneuver: Maneuver,
        ego_accel: float,
        follower_accel: float,
    ) -> CandidateScore:
        cfg = self.config
        ego_s, ego_v = ego.s, ego.speed
        front = lane.front
        rear = lane.rear
        front_s, front_v = (front.s, front.speed) if front else (0.0, 0.0)
        rear_s, rear_v = (rear.s, rear.speed) if rear else (0.0, 0.0)
        min_front_gap = float("inf")
        min_rear_gap = float("inf")
        min_ttc = float("inf")
        max_front_deficit = 0.0
        max_rear_deficit = 0.0
        safe = True

        for step in range(1 + max(1, round(cfg.horizon / cfg.dt))):
            if step:
                ego_s, ego_v = propagate(ego_s, ego_v, ego_accel, cfg.dt, cfg.speed_limit)
            if front:
                if step:
                    front_s, front_v = propagate(front_s, front_v, front.accel, cfg.dt, cfg.speed_limit)
                front_gap = front_s - ego_s - 0.5 * (ego.length + front.length)
                min_front_gap = min(min_front_gap, front_gap)
                min_ttc = min(min_ttc, ttc(front_gap, ego_v - front_v))
                required_front = front_safe_distance(ego_v, front_v, cfg)
                max_front_deficit = max(
                    max_front_deficit,
                    max(0.0, required_front - front_gap) / max(required_front, 1.0),
                )
                if (
                    front_gap <= cfg.collision_gap
                    or front_gap < cfg.hard_safety_ratio * required_front
                ):
                    safe = False
            if rear:
                applied_rear_accel = follower_accel if maneuver != Maneuver.KEEP else rear.accel
                if step:
                    rear_s, rear_v = propagate(rear_s, rear_v, applied_rear_accel, cfg.dt, cfg.speed_limit)
                rear_gap = ego_s - rear_s - 0.5 * (ego.length + rear.length)
                min_rear_gap = min(min_rear_gap, rear_gap)
                min_ttc = min(min_ttc, ttc(rear_gap, rear_v - ego_v))
                required_rear = rear_safe_distance(ego_v, rear_v, cfg)
                max_rear_deficit = max(
                    max_rear_deficit,
                    max(0.0, required_rear - rear_gap) / max(required_rear, 1.0),
                )
                if rear_gap <= cfg.collision_gap:
                    safe = False
                if (
                    maneuver != Maneuver.KEEP
                    and rear_gap < cfg.hard_safety_ratio * required_rear
                ):
                    safe = False

        safety_cost = max_front_deficit**2 + max_rear_deficit**2
        if isfinite(min_ttc):
            safety_cost += (max(0.0, cfg.minimum_ttc - min_ttc) / cfg.minimum_ttc) ** 2

        efficiency_cost = ((cfg.desired_speed - ego_v) / max(cfg.desired_speed, 1.0)) ** 2
        comfort_cost = (ego_accel / max(abs(min(cfg.ego_accelerations)), max(cfg.ego_accelerations), 1.0)) ** 2
        lane_change_cost = cfg.weight_lane_change if maneuver != Maneuver.KEEP else 0.0
        total = (
            cfg.weight_safety * safety_cost
            + cfg.weight_efficiency * efficiency_cost
            + cfg.weight_comfort * comfort_cost
            + lane_change_cost
            + (10_000.0 if not safe else 0.0)
        )
        return CandidateScore(
            maneuver=maneuver,
            ego_accel=ego_accel,
            follower_accel=follower_accel,
            total_cost=total,
            safety_cost=safety_cost,
            efficiency_cost=efficiency_cost,
            comfort_cost=comfort_cost,
            safe=safe,
            min_front_gap=min_front_gap,
            min_rear_gap=min_rear_gap,
            min_ttc=min_ttc,
        )
