import math
import unittest

from core import (
    FsmConfig,
    GameRlLongitudinalFusion,
    LaneChangeFsm,
    Maneuver,
    ResidualAction,
    StackelbergLaneChange,
)
from core.types import CandidateScore, GameDecision
from core.dynamics import propagate, ttc
from simulation.monte_carlo import run_monte_carlo
from simulation.scenarios import validation_scenarios


class DynamicsTests(unittest.TestCase):
    def test_propagate_stops_without_reversing(self):
        position, speed = propagate(0.0, 2.0, -4.0, 1.0, 35.0)
        self.assertAlmostEqual(position, 0.5)
        self.assertEqual(speed, 0.0)

    def test_speed_limit_cruise(self):
        self.assertEqual(propagate(0.0, 34.0, 2.0, 1.0, 35.0), (34.75, 35.0))
        for speed in (35.0, 36.0):
            self.assertEqual(propagate(1.0, speed, 2.0, 1.0, 35.0), (36.0, 35.0))

    def test_ttc_sign(self):
        self.assertEqual(ttc(0.0, 5.0), 0.0)
        self.assertEqual(ttc(-1.0, -2.0), 0.0)
        self.assertEqual(ttc(20.0, 5.0), 4.0)
        self.assertTrue(math.isinf(ttc(20.0, -5.0)))


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.solver = StackelbergLaneChange()
        self.scenarios = {scenario.name: scenario for scenario in validation_scenarios()}

    def test_initial_gaps_before_vehicles_separate(self):
        from core import LaneSnapshot, SceneSnapshot, VehicleState

        ego = VehicleState(0, 15)
        rear = VehicleState(-4, 0)
        scene = SceneSnapshot(
            ego,
            LaneSnapshot(True, rear=rear),
            LaneSnapshot(True, front=VehicleState(4, 35)),
            LaneSnapshot(True, rear=VehicleState(-9, 0)),
        )
        decision = self.solver.solve(scene)
        self.assertFalse(decision.safe)
        for maneuver in (Maneuver.KEEP, Maneuver.LEFT):
            self.assertEqual(decision.scores[maneuver].min_ttc, 0.0)
        self.assertAlmostEqual(decision.scores[Maneuver.RIGHT].min_rear_gap, 4.2)
        self.assertGreaterEqual(self.solver._follower_cost(ego, rear, 0, 0), 1000)

    def test_initial_front_deficit_cannot_be_erased_by_braking(self):
        from core import LaneSnapshot, SceneSnapshot, VehicleState

        scene = SceneSnapshot(
            VehicleState(100, 25), LaneSnapshot.unavailable(),
            LaneSnapshot(True, front=VehicleState(165, 18)), LaneSnapshot.unavailable(),
        )
        self.assertFalse(self.solver.solve(scene).safe)

    def test_regression_scenarios(self):
        for scenario in self.scenarios.values():
            with self.subTest(scenario=scenario.name):
                actual = self.solver.solve(scenario.scene)
                self.assertEqual(actual.maneuver, scenario.expected)

    def test_empty_target_lane_is_valid(self):
        decision = self.solver.solve(self.scenarios["blocked_free_left"].scene)
        self.assertIn(Maneuver.LEFT, decision.scores)
        self.assertTrue(decision.scores[Maneuver.LEFT].safe)
        self.assertEqual(
            len(decision.candidates[Maneuver.LEFT]),
            len(self.solver.config.ego_accelerations),
        )
        self.assertIn(decision.target_accel, decision.safe_accelerations())

    def test_unavailable_lane_is_not_scored(self):
        decision = self.solver.solve(self.scenarios["adjacent_unavailable"].scene)
        self.assertNotIn(Maneuver.LEFT, decision.scores)
        self.assertNotIn(Maneuver.RIGHT, decision.scores)

    def test_fast_rear_target_is_rejected(self):
        decision = self.solver.solve(self.scenarios["fast_rear_left"].scene)
        self.assertFalse(decision.scores[Maneuver.LEFT].safe)
        self.assertTrue(decision.scores[Maneuver.KEEP].safe)

    def test_no_feasible_candidate_requests_emergency_braking(self):
        decision = self.solver.solve(self.scenarios["boxed_in_emergency"].scene)
        self.assertEqual(decision.maneuver, Maneuver.KEEP)
        self.assertFalse(decision.safe)
        self.assertEqual(decision.target_accel, min(self.solver.config.ego_accelerations))
        self.assertEqual(decision.reason, "no_feasible_candidate")

    def test_full_rss_distance_is_a_hard_front_constraint(self):
        from core.safety import front_safe_distance
        from core.types import LaneSnapshot, SceneSnapshot, VehicleState

        scene = SceneSnapshot(
            ego=VehicleState(100.0, 25.0),
            left=LaneSnapshot.unavailable(),
            current=LaneSnapshot(True, front=VehicleState(145.0, 23.0)),
            right=LaneSnapshot.unavailable(),
        )
        decision = self.solver.solve(scene)
        coast = next(
            candidate
            for candidate in decision.candidates[Maneuver.KEEP]
            if candidate.ego_accel == 0.0
        )
        required = front_safe_distance(25.0, 23.0, self.solver.config)
        self.assertGreater(coast.min_front_gap, 0.75 * required)
        self.assertLess(coast.min_front_gap, required)
        self.assertFalse(coast.safe)

    def test_random_invariants(self):
        result = run_monte_carlo(samples=200, seed=7)
        self.assertTrue(result.passed, result)

    def test_research_target_speed_is_25_mps(self):
        from core.config import GameConfig
        from ppo.config import RESIDUAL_REWARD_CONFIG

        self.assertEqual(GameConfig().desired_speed, 25.0)
        self.assertEqual(RESIDUAL_REWARD_CONFIG["desired_speed"], 25.0)


class FsmTests(unittest.TestCase):
    def test_lane_change_is_single_pulse_and_locked(self):
        solver = StackelbergLaneChange()
        decision = solver.solve({s.name: s for s in validation_scenarios()}["blocked_free_left"].scene)
        fsm = LaneChangeFsm(FsmConfig(preparation_time=0.5, minimum_confidence=0.0, minimum_improvement=0.0))
        first = fsm.update(decision, 0.25)
        second = fsm.update(decision, 0.25)
        third = fsm.update(decision, 0.25)
        self.assertIsNone(first.trigger)
        self.assertIsNone(second.trigger)
        self.assertEqual(third.trigger, Maneuver.LEFT)
        self.assertIsNone(fsm.update(decision, 0.25).trigger)

    def test_execution_aborts_after_persistent_unsafe_target(self):
        solver = StackelbergLaneChange()
        scenes = {s.name: s for s in validation_scenarios()}
        safe = solver.solve(scenes["blocked_free_left"].scene)
        unsafe = solver.solve(scenes["fast_rear_left"].scene)
        fsm = LaneChangeFsm(
            FsmConfig(
                preparation_time=0.0,
                unsafe_confirmation_time=0.5,
                minimum_confidence=0.0,
                minimum_improvement=0.0,
            )
        )
        fsm.update(safe, 0.1)
        self.assertEqual(fsm.update(safe, 0.1).trigger, Maneuver.LEFT)
        self.assertFalse(fsm.update(unsafe, 0.25).abort)
        self.assertTrue(fsm.update(unsafe, 0.25).abort)


class LongitudinalRlBoundaryTests(unittest.TestCase):
    def test_speed_reference_persists_across_neutral_command(self):
        from adapters.highway_env import integrate_speed_reference

        accelerated = integrate_speed_reference(20.0, 1.0, 0.5, 35.0)
        held = integrate_speed_reference(accelerated, 0.0, 0.5, 35.0)
        self.assertEqual(accelerated, 20.5)
        self.assertEqual(held, accelerated)

    def test_residual_gate_only_opens_contextually_valid_actions(self):
        from adapters.highway_env import HighwayGamePolicy
        from core.types import LaneSnapshot, SceneSnapshot, VehicleState

        def score(acceleration, maneuver=Maneuver.KEEP):
            return CandidateScore(
                maneuver=maneuver,
                ego_accel=acceleration,
                follower_accel=0.0,
                total_cost=abs(acceleration - 1.0),
                safety_cost=0.0,
                efficiency_cost=0.0,
                comfort_cost=0.0,
                safe=True,
            )

        candidates = tuple(score(value) for value in (-1.0, 0.0, 1.0, 2.0))
        left_candidates = tuple(
            score(value, Maneuver.LEFT) for value in (-1.0, 0.0, 1.0, 2.0)
        )
        decision = GameDecision(
            maneuver=Maneuver.KEEP,
            target_accel=1.0,
            confidence=1.0,
            improvement=0.0,
            safe=True,
            reason="test",
            scores={Maneuver.KEEP: candidates[2]},
            candidates={Maneuver.KEEP: candidates, Maneuver.LEFT: left_candidates},
        )
        policy = HighwayGamePolicy()
        open_scene = SceneSnapshot(
            ego=VehicleState(s=0.0, speed=20.0, accel=0.0),
            left=LaneSnapshot.unavailable(),
            current=LaneSnapshot(available=True),
            right=LaneSnapshot.unavailable(),
        )
        self.assertEqual(
            policy.residual_eligibility(open_scene, decision, Maneuver.KEEP, 0.5)[:2],
            (True, True),
        )
        target_speed_scene = SceneSnapshot(
            ego=VehicleState(s=0.0, speed=25.0, accel=1.0),
            left=LaneSnapshot.unavailable(),
            current=LaneSnapshot(available=True),
            right=LaneSnapshot.unavailable(),
        )
        self.assertEqual(
            policy.residual_eligibility(
                target_speed_scene, decision, Maneuver.KEEP, 0.5
            )[:2],
            (False, False),
        )
        lane_change_scene = SceneSnapshot(
            ego=VehicleState(s=0.0, speed=24.0, accel=1.0),
            left=LaneSnapshot(available=True),
            current=LaneSnapshot(available=True),
            right=LaneSnapshot.unavailable(),
        )
        self.assertEqual(
            policy.residual_eligibility(
                lane_change_scene, decision, Maneuver.LEFT, 0.5
            )[:2],
            (True, False),
        )

    def test_pilot_gate_rejects_efficiency_loss(self):
        from tools.summarize_residual_pilot import acceptance_gates

        gates = acceptance_gates(
            collision_increase=0.0,
            ttc_decrease=0.0,
            jerk_increase_fraction=-0.25,
            p95_jerk_increase_fraction=-0.10,
            yaw_rate_increase_fraction=-0.10,
            mean_speed_delta=-0.51,
            intervention_fraction=0.01,
            non_neutral_fraction=0.30,
        )
        self.assertFalse(gates["mean_speed"])
        self.assertFalse(all(gates.values()))

    def test_pilot_gate_accepts_comfort_gain_without_speed_loss(self):
        from tools.summarize_residual_pilot import acceptance_gates

        gates = acceptance_gates(
            collision_increase=0.0,
            ttc_decrease=0.0,
            jerk_increase_fraction=-0.08,
            p95_jerk_increase_fraction=-0.06,
            yaw_rate_increase_fraction=-0.07,
            mean_speed_delta=-0.10,
            intervention_fraction=0.01,
            non_neutral_fraction=0.10,
        )
        self.assertTrue(all(gates.values()), gates)

    def test_residual_reward_prefers_safe_smooth_efficiency_gain(self):
        from ppo.config import RESIDUAL_REWARD_CONFIG
        from ppo.residual_env import shape_residual_reward

        neutral, _ = shape_residual_reward(
            speed_after=20.0,
            actual_accel=0.0,
            previous_actual_accel=0.0,
            yaw_rate=0.0,
            safety_intervened=False,
            crashed=False,
            dt=0.5,
            weights=RESIDUAL_REWARD_CONFIG,
        )
        efficient, _ = shape_residual_reward(
            speed_after=20.5,
            actual_accel=0.0,
            previous_actual_accel=0.0,
            yaw_rate=0.0,
            safety_intervened=False,
            crashed=False,
            dt=0.5,
            weights=RESIDUAL_REWARD_CONFIG,
        )
        unsafe, components = shape_residual_reward(
            speed_after=20.5,
            actual_accel=2.0,
            previous_actual_accel=0.0,
            yaw_rate=0.2,
            safety_intervened=True,
            crashed=True,
            dt=0.5,
            weights=RESIDUAL_REWARD_CONFIG,
        )
        self.assertGreater(efficient, neutral)
        self.assertLess(unsafe, neutral)
        self.assertLess(components["safety_penalty"], 0.0)
        self.assertLess(components["jerk_penalty"], 0.0)
        self.assertLess(components["yaw_rate_penalty"], 0.0)
    def test_ppo_has_no_lateral_authority(self):
        from ppo.config import ENV_CONFIG

        action = ENV_CONFIG["action"]
        self.assertTrue(action["longitudinal"])
        self.assertFalse(action["lateral"])

    def test_residual_actions_do_not_include_lateral_commands(self):
        from ppo.config import RESIDUAL_ACTIONS

        self.assertEqual(
            RESIDUAL_ACTIONS,
            ("SLOWER_RESIDUAL", "NEUTRAL_RESIDUAL", "FASTER_RESIDUAL"),
        )

    def test_unsafe_faster_residual_is_projected_to_game_safe_set(self):
        def score(acceleration, safe, cost):
            return CandidateScore(
                maneuver=Maneuver.KEEP,
                ego_accel=acceleration,
                follower_accel=0.0,
                total_cost=cost,
                safety_cost=0.0 if safe else 1.0,
                efficiency_cost=0.0,
                comfort_cost=0.0,
                safe=safe,
            )

        candidates = (score(-1.0, True, 2.0), score(0.0, True, 1.0), score(1.0, False, 10_000.0))
        decision = GameDecision(
            maneuver=Maneuver.KEEP,
            target_accel=0.0,
            confidence=1.0,
            improvement=0.0,
            safe=True,
            reason="test",
            scores={Maneuver.KEEP: candidates[1]},
            candidates={Maneuver.KEEP: candidates},
        )
        command = GameRlLongitudinalFusion().select(
            decision,
            ResidualAction.FASTER,
            dt=0.5,
            observed_accel=0.0,
        )
        self.assertEqual(command.requested_accel, 1.0)
        self.assertEqual(command.target_accel, 0.0)
        self.assertTrue(command.safety_intervened)
        self.assertIn(command.target_accel, command.safe_accelerations)

    def test_neutral_residual_reproduces_game_nominal(self):
        solver = StackelbergLaneChange()
        scenario = {item.name: item for item in validation_scenarios()}["blocked_free_left"]
        decision = solver.solve(scenario.scene)
        command = GameRlLongitudinalFusion().select(
            decision,
            ResidualAction.NEUTRAL,
        )
        self.assertEqual(command.target_accel, decision.target_accel)
        self.assertFalse(command.safety_intervened)


if __name__ == "__main__":
    unittest.main()
