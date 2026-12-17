"""Deterministic extension scenarios, runnable without data or an installed CARLA."""
from types import SimpleNamespace
from io import BytesIO
import unittest

import numpy as np
import pandas as pd

from adapters.carla_low import Servo, Road, TownRoad, Fleet, read_state
from adapters.hee import paired_rows, extract
from simulation.planning.highway import OURS, run, warmup
from simulation.planning.model import DT, HOME, TARGET, STAY, Scene, Car
from simulation.planning.robustness import CONDITIONS, Conditions, Trial, linear_following
from simulation.planning.world import advance, sample
from tests.test_chapter3_highway_game import CAL
from tools.extension.hee_scale import fit_scale, cross_validate

CASE = (29., 16., 18., 31.5, 58., .7)


class Robustness(unittest.TestCase):
    def test_matched_start_and_frozen_path(self):
        history = warmup(*CASE)
        ref, traces = run(history, CASE[-1], OURS, CAL)
        trial = Trial(7, CONDITIONS['reference'], CASE[0])
        current, replay = run(history, CASE[-1], OURS, CAL, experiment=trial)
        self.assertEqual(current, ref)
        self.assertEqual(traces, replay)
        other = Trial(7, CONDITIONS['linear'], CASE[0]).history(CASE)
        np.testing.assert_allclose(np.array(other[-1][1])[:, :2],
                                   np.array(history[-1][1])[:, :2], rtol=0., atol=1.e-6)
        self.assertNotEqual(other[0][1].adjacent, history[0][1].adjacent)
        before, after = [Trial(7, CONDITIONS[k], CASE[0])
                         for k in ('linear_history', 'linear_execution')]
        self.assertEqual(before.history(CASE), other)
        self.assertEqual(after.history(CASE), history)
        args = (history[-1][1], HOME, 0., CASE[-1], 30.)
        self.assertEqual(before.rear(*args), trial.rear(*args))
        self.assertEqual(after.rear(*args), Trial(7, CONDITIONS['linear'], CASE[0]).rear(*args))
        self.assertNotEqual(before.rear(*args), after.rear(*args))

    def test_delay_and_invalid_settings(self):
        trial = Trial(7, CONDITIONS['delay'], 26.)
        self.assertEqual([trial.actuate(i) for i in range(1,7)], [0.,0.,0.,0.,1,2])
        for settings in [dict(delay=.01), dict(signal=.3), dict(filtered=True), dict(delay=-.5)]:
            with self.assertRaises(ValueError):
                Conditions(**settings)

    def test_signal_intervention_keeps_intrusion(self):
        scene = warmup(*CASE)[-1][1]
        on, off = (Trial(7, CONDITIONS['signal_'+name], 29.) for name in ('on','off'))
        for h in (.7, 1.3, 2.):
            def rear(trial, y, age):
                return trial.rear(scene, y, age, h, 30.)
            self.assertAlmostEqual(rear(on, HOME, 0.), rear(off, HOME, 1.))
            self.assertLess(rear(on, HOME, 1.), rear(off, HOME, 1.))
            self.assertAlmostEqual(rear(on, TARGET, 1.), rear(off, TARGET, 1.))
            self.assertLess(rear(off, TARGET, 1.), rear(off, HOME, 1.))

    def test_measurements_paired_and_causal(self):
        history = warmup(*CASE)
        noisy, copy, filtered = [Trial(37, CONDITIONS[k], 29.) for k in ('noise','noise_delay','filtered')]
        for i, (t, scene) in enumerate(history):
            a, b, c = (trial.observe(t, scene) for trial in (noisy, copy, filtered))
            self.assertEqual(a, b)
            self.assertEqual(c.ego, scene.ego)
            self.assertNotEqual(a.adjacent, scene.adjacent)
            self.assertEqual(a == c, not i)
        with self.assertRaises(ValueError):
            filtered.observe(t, scene)

    def test_random_bounds_and_delay(self):
        rng = np.random.default_rng(2026)
        for _ in range(120):
            r = Car(0., rng.uniform(0., 35.))
            f = Car(rng.uniform(1.,100.), rng.uniform(0.,35.))
            a = linear_following(r, f, rng.uniform(.5,2.5), 30.)
            self.assertTrue(-5. <= a <= 1.5)
            n = int(rng.integers(11))
            trial = Trial(7, Conditions(delay=n*DT), 26.)
            series = rng.normal(size=20).tolist()
            self.assertEqual([trial.actuate(x) for x in series], ([0.]*n+series)[:20])

    def test_high_rate_between_decisions_only(self):
        history = warmup(*CASE)
        trial = Trial(37, CONDITIONS['filtered_20hz_delay'], CASE[0])
        baseline = Trial(37, CONDITIONS['filtered_delay'], CASE[0])
        for t, scene in history:
            self.assertEqual(trial.observe(t, scene), baseline.observe(t, scene))
        for k in range(1, 10):
            trial.observe(k*DT, scene)
        self.assertNotEqual(trial.observe(.5, scene), baseline.observe(.5, scene))
        for a, b in zip(trial.filters, baseline.filters):
            self.assertLess(a.P[0,0], b.P[0,0])
            self.assertTrue((np.linalg.eigvalsh(a.P) > 0.).all())
        fresh = Trial(37, CONDITIONS['filtered_20hz_delay'], CASE[0])
        _, rows = run(history, CASE[-1], OURS, CAL, experiment=fresh)
        self.assertGreater(len(rows),10)
        self.assertAlmostEqual(fresh.filters[0].time, rows[-1][0], delta=DT+1.e-8)


class RealCutins(unittest.TestCase):
    def data(self, shift=0.):
        frames = []
        for t in range(210):
            # A 25 m/s car replaces the leader in frame 150.
            frames.extend([(1,t,t+shift*max(t-150,0),1,2.), (2,t,t+60.,1,2.),
                           (3,t,t+30.,1 if t >= 150 else 2, .06*(t-150))])
        return pd.DataFrame(frames, columns=['objectid','frameid','s','lane','d'])

    def test_crossing_and_future_exclusion(self):
        a, = extract(paired_rows(self.data()))
        b, = extract(paired_rows(self.data(.1)))
        self.assertEqual((a.vehicle,a.leader,a.frame), (1,3,150))
        self.assertEqual(a.history, b.history)
        self.assertEqual(a.current, b.current)
        self.assertAlmostEqual(a.current.gap, 25.2)
        self.assertAlmostEqual(a.history[-1][0].gap, 55.2)
        self.assertAlmostEqual(a.target_speed, 25.)
        self.assertAlmostEqual(b.target_speed, 27.5)
        df = self.data()
        self.assertEqual(list(extract(paired_rows(df[df.frameid != 167]))), [])
        with self.assertRaises(ValueError):
            paired_rows(pd.concat([df,df]))

    def test_scaling_is_learned_on_other_videos(self):
        self.assertEqual(fit_scale(np.array([0.]),np.array([5.])), 0.)
        df = pd.DataFrame(dict(video=[1,1,2],target=[10.,10.,11.],cv=10.,posterior=12.,
                               ridge=11.,prior=14.,assumed_length=4.8))
        a = cross_validate(df)
        df.loc[0:1,'target'] = 30.
        b = cross_validate(df)
        self.assertEqual(a.adjusted_posterior.tolist(), [11.,11.,10.])
        self.assertEqual(b.adjusted_posterior.tolist(), [11.,11.,12.])


class PhysicalInterface(unittest.TestCase):
    def test_video_buffer_matches_frames(self):
        fleet = Fleet(None,None)
        fleet.encoder = SimpleNamespace(stdin=BytesIO())
        fleet.expected, fleet.frame = 100, 102
        for i in [98, 99, 100, 101]:
            fleet.images.put(SimpleNamespace(frame=i, raw_data=bytes([i])))
        fleet.record_frame()
        self.assertEqual(fleet.frames,2)
        self.assertEqual(fleet.encoder.stdin.getvalue(),bytes([100,101]))
        fleet.images.put(SimpleNamespace(frame=103,raw_data=b''))
        with self.assertRaises(RuntimeError):
            fleet.record_frame()

    def test_town_road_round_trip(self):
        def waypoint(s):
            p = SimpleNamespace(x=500-s, y=10.+.02*s, z=.015*s)
            return SimpleNamespace(transform=SimpleNamespace(location=p), lane_width=3.5,
                                   get_left_lane=lambda:SimpleNamespace(lane_width=3.5))
        road_map = SimpleNamespace(get_waypoint_xodr=lambda *args:
                                   SimpleNamespace(next=lambda s:[waypoint(s)]))
        road = TownRoad(road_map)
        rng = np.random.default_rng(19)
        for _ in range(100):
            s, y = rng.uniform(-110.,450.), rng.uniform(HOME,TARGET)
            x, py, z, angle = road.spawn(s,y)
            projected, d, seg = road.locate(SimpleNamespace(x=x,y=py))
            self.assertAlmostEqual(projected,s)
            self.assertAlmostEqual(d+HOME,y)
            self.assertGreater(z,0.)
            self.assertAlmostEqual(seg.heading,angle)
        with self.assertRaises(RuntimeError):
            road.locate(SimpleNamespace(x=-600.,y=0.))

    def test_coordinate_and_steering_sign(self):
        x,y = Road().coordinates(12., HOME)
        self.assertEqual(y, 5.25)
        pose = SimpleNamespace(location=SimpleNamespace(x=x,y=y),rotation=SimpleNamespace(yaw=-5.))
        actor = SimpleNamespace(get_transform=lambda:pose, get_velocity=lambda:SimpleNamespace(x=25.,y=-1.),
                                get_acceleration=lambda:SimpleNamespace(x=.3,y=0.))
        car, y, dy, yaw = read_state(actor)
        self.assertEqual((car,y,dy), (Car(12.,25.,.3), HOME, 1.))
        self.assertAlmostEqual(yaw,np.radians(5.))
        self.assertLess(Servo(25.).command((car,y,dy,0.),0.,(TARGET,0.,0.))[2], 0.)
        rng = np.random.default_rng(19)
        for _ in range(500):
            gas, brake, steer = Servo(rng.uniform(0,35)).command(
                (car, rng.uniform(-2.,8.),0., rng.uniform(-.2,.2)), rng.uniform(-6.,4.), (HOME,0.,0.))
            self.assertTrue(0 <= gas <= 1 and 0 <= brake <= 1 and -1 <= steer <= 1)
            self.assertEqual(gas*brake, 0.)

    def test_external_ticks_close_the_loop(self):
        history = warmup(*CASE)

        class Plant:
            center_tolerance = .2
            scene = history[-1][1]
            initial_row = sample(0.,scene,STAY)

            def step(self, t, a, ra, path):
                self.scene = Scene(*(advance(car, u, DT) for car, u in zip(self.scene, (a,ra,0.,0.))))
                return self.scene, sample(t+DT, self.scene, path)

        expected, traces = run(history, CASE[-1], OURS, CAL)
        result, ticks = run(history, CASE[-1], OURS, CAL, plant=Plant())
        self.assertEqual(result['status'], 'finished')
        self.assertEqual(result['order'], expected['order'])
        np.testing.assert_allclose(ticks[:-1], traces[:-1], atol=1.e-7)
        self.assertTrue(0 <= ticks[-1][0]-traces[-1][0] < DT)
