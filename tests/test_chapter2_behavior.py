import math
from random import Random
import unittest

from adapters.highway_env import HighwayGamePolicy
from core import LaneSnapshot, Maneuver, SceneSnapshot, VehicleState, StackelbergLaneChange
from core.behavior import Belief, Following, idm, infer
from core.interaction import InteractionGame, MODES, RearTracker, combine
from simulation.monte_carlo import _random_lane


def scene(t=0., leader=2, speed=25.):
    return SceneSnapshot(VehicleState(0., 25.),
                         LaneSnapshot(True, VehicleState(6., 25., vehicle_id=leader),
                                      VehicleState(-28., speed, vehicle_id=1)),
                         LaneSnapshot(True), LaneSnapshot.unavailable(), timestamp=t)


class BehaviorTests(unittest.TestCase):
    def test_filter_and_bad_inputs(self):
        state = Following(20, 20, 25)
        for h in Belief().headways:
            p = infer([(state, idm(state, h))] * 10, sigma=0.4)
            self.assertAlmostEqual(p.mean, h, places=3)
            self.assertLess(p.std, Belief().std)
        with self.assertRaises(ValueError):
            infer([(state, math.nan)])
        with self.assertRaises(ValueError):
            Belief(weights=(0., -1., 2.))
        with self.assertRaises(ValueError):
            Following(10, 10, 0)
        with self.assertRaises(ValueError):
            infer([], sigma=0)
        self.assertTrue(all(p > 0 for p in infer([(state, 15.)] * 10, sigma=.1).weights))

    def test_history_resets_and_repeated_queries(self):
        tracker = RearTracker(Belief(), .75)
        prior = tracker.update(scene())[Maneuver.LEFT]
        second = scene(.5, speed=24.)
        updated = tracker.update(second)
        self.assertNotEqual(prior, updated[Maneuver.LEFT])
        self.assertEqual(updated, tracker.update(second))
        self.assertEqual(prior, tracker.update(scene(1., leader=3))[Maneuver.LEFT])
        self.assertEqual(prior, tracker.update(scene(3., leader=3))[Maneuver.LEFT])
        for k in range(20):
            tracker.update(scene(4. + k / 2))
        self.assertEqual(len(tracker.tracks[(1, 2)]), 11)
        game = InteractionGame("posterior_game", Belief(), .75)
        game.solve(scene())
        HighwayGamePolicy(game).reset()
        self.assertFalse(game.tracker.tracks)

    def test_conditioning_and_game_preference(self):
        s = scene()
        def response(mode, accel, h=1.3):
            model = InteractionGame(mode, Belief(), .75)
            return model.responses(s.ego, s.left, accel, Belief((h,), (1.,)))
        for mode in ("cv", "history_idm"):
            self.assertEqual(response(mode, -3), response(mode, 2))
        self.assertNotEqual(response("conditional_idm", -3), response("conditional_idm", 2))
        self.assertEqual(response("posterior_game", 0, .7), {0.: 1.})
        self.assertEqual(response("posterior_game", 0, 2.), {-2.: 1.})
        game = InteractionGame("posterior_game", Belief(), .75)
        prior = game.solve(s).scores[Maneuver.LEFT]
        updated = game.solve(scene(.5)).scores[Maneuver.LEFT]
        self.assertNotAlmostEqual(prior.follower_accel, updated.follower_accel)

    def test_unsafe_hypothesis_cannot_be_averaged_away(self):
        s = scene()
        model = StackelbergLaneChange()
        lane = LaneSnapshot(True, rear=s.left.rear)
        a, b = [model._joint_cost(s.ego, lane, Maneuver.LEFT, 0, accel) for accel in (-2., 1.)]
        self.assertTrue(a.safe)
        self.assertFalse(b.safe)
        score = combine([(a, 1 - 1e-9), (b, 1e-9)])
        self.assertFalse(score.safe)
        self.assertEqual(score.min_rear_gap, b.min_rear_gap)

    def test_rear_closing_changes_lane_intent_against_cv(self):
        # One of the reproducible grid cells. No execution or forced exploration.
        s = SceneSnapshot(VehicleState(0, 12),
                          LaneSnapshot(True, rear=VehicleState(-33.8, 16)),
                          LaneSnapshot(True, front=VehicleState(94.8, 2)),
                          LaneSnapshot.unavailable())
        cv = InteractionGame("cv", Belief(), .75).solve(s)
        game = InteractionGame("prior_game", Belief(weights=(.9, .05, .05)), .75).solve(s)
        self.assertEqual(cv.maneuver, Maneuver.LEFT)
        self.assertEqual(game.maneuver, Maneuver.KEEP)
        self.assertTrue(cv.safe and game.safe)

    def test_probability_shift_preserves_hard_feasibility(self):
        s = SceneSnapshot(VehicleState(0, 12),
                          LaneSnapshot(True, rear=VehicleState(-15.8, 11)),
                          LaneSnapshot(True, front=VehicleState(64.8, 2)),
                          LaneSnapshot.unavailable())
        short, long = [InteractionGame("prior_game", Belief(weights=w), .75).solve(s)
                       for w in ((.9, .05, .05), (.05, .05, .9))]
        self.assertEqual(short.safe_accelerations(Maneuver.LEFT), long.safe_accelerations(Maneuver.LEFT))
        self.assertTrue(any(a.safe and abs(a.total_cost - b.total_cost) > 1e-6 for a, b in
                            zip(short.candidates[Maneuver.LEFT], long.candidates[Maneuver.LEFT])))

    def test_randomized_modes(self):
        rng = Random(2026)
        for mode in MODES:
            model = InteractionGame(mode, Belief(), .75)
            for _ in range(60):
                s = SceneSnapshot(VehicleState(100., rng.uniform(10, 33)),
                                  _random_lane(rng, 100.), _random_lane(rng, 100.),
                                  LaneSnapshot.unavailable())
                decision = model.solve(s)
                self.assertTrue(s.lane(decision.maneuver).available)
                self.assertTrue(all(math.isfinite(c.total_cost) for c in decision.scores.values()))
                if decision.maneuver != Maneuver.KEEP:
                    self.assertTrue(decision.is_safe(decision.maneuver))
