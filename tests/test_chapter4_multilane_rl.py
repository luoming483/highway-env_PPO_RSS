import unittest
from dataclasses import replace

import numpy as np
from gymnasium.utils.env_checker import check_env

from core.fsm import LaneChangeState
from ppo.multilane_env import MultiLaneWeightEnv, weights
from simulation.planning.multilane import (
    BASE, BRANCHES, CONFIG, DES, GAP, LANES, LEFT, LENGTH, REGIMES, RIGHT, ROAD, T, TTC,
    Car, Corridor, Lateral, abort_path, envelope, make_case, make_divergent_case,
    measure, objective, quadratic, weighted_qp)


class MultiLaneWeightTests(unittest.TestCase):
    def test_normalized_grid(self):
        from itertools import product
        actions = list(product((-1., 0., 1.), repeat=3))
        grid = weights(actions)
        self.assertTrue(np.allclose(weights([-1]*3), weights([1]*3)))
        for i in (0, 13, 26):
            np.testing.assert_array_equal(grid[i], BASE)
        np.testing.assert_allclose(grid.sum(axis=1), 1.5)
        np.testing.assert_allclose(weights([-2, 2, 2]), weights([-1, 1, 1]))
        ratios = grid[:, 0]/grid[:, 2]
        np.testing.assert_allclose([ratios.min(), ratios.max()], [.5, 32.])

    def test_physical_transition(self):
        car = Car(0., 19., 0.)
        box = envelope(np.full_like(T, LANES[1]), np.zeros_like(T), car.v)
        commands = [weighted_qp(car, box, [], weights(a))[0]
                    for a in ([-1, 1, 1], [0]*3, [1, -1, -1])]
        np.testing.assert_allclose(commands, [.060403, .331652, 1.010957], atol=1e-6)
        rng = np.random.default_rng(2910)
        for _ in range(100):
            car = Car(0., rng.uniform(10., 30.), rng.uniform(-3., 2.))
            w = weights(rng.uniform(-1., 1., 3))
            u = rng.uniform(-3., 2., 4)
            h, q = quadratic(car, w)
            offset = 1.5*w[0]*((car.v-DES)/DES)**2 + w[2]*car.a**2/4
            self.assertAlmostEqual(objective(car, u, w), u@h@u+q@u+offset)

    def test_qp(self):
        car = Car(0., DES-2., .3)
        box = envelope(np.full_like(T, LANES[1]), np.zeros_like(T), car.v)
        for w in (BASE, weights([-1., 1., 1.]), weights([1., -1., -1.])):
            h, q = quadratic(car, w)
            self.assertGreater(np.linalg.eigvalsh(h).min(), 0.)
            u = weighted_qp(car, box, [], w)
            np.testing.assert_array_equal(u, np.linalg.solve(2*h, -q))
            np.testing.assert_allclose(u, weighted_qp(car, box, [], w, force_slsqp=True), atol=1e-9)
            z = np.array([.4, -.2, 0., .1])
            self.assertAlmostEqual(objective(car, z, w)-objective(car, u, w),
                                   z@h@z+q@z-u@h@u-q@u)

    def test_both_directions_and_cooldown(self):
        case = make_case("S3", 4100)
        for flip, direction in ((False, LEFT), (True, RIGHT)):
            traffic = tuple(replace(c, idx=2-c.idx) for c in case.traffic) if flip else case.traffic
            w = Corridor(replace(case, idx=2 if flip else 0, traffic=traffic))
            for _ in range(2):
                w.cycle(BASE)
                self.assertEqual(w.fsm.state, LaneChangeState.PREPARATION)
                self.assertEqual(w.fsm.locked_maneuver, direction)
            w.cycle(BASE)
            self.assertEqual(w.fsm.state, LaneChangeState.EXECUTION)
            self.assertEqual(w.locked.target, LANES[1])
            for _ in range(6):
                w.cycle(BASE)
            self.assertEqual(w.changes, 1)
            for _ in range(4):
                self.assertEqual(w.fsm.state, LaneChangeState.COOLDOWN)
                w.cycle(BASE)
            self.assertEqual(w.fsm.state, LaneChangeState.LANE_KEEPING)

    def test_abort(self):
        for start, dest in ((1, 2), (2, 1), (1, 0)):
            p = Lateral(2., LANES[dest], LANES[start])
            back = abort_path(p, 3.)
            self.assertEqual(back.duration, 2.25)
            np.testing.assert_allclose(back.at(3.), p.at(3.))
            np.testing.assert_allclose(back.at(5.25), [LANES[start], 0., 0.], atol=1e-12)

    def test_blocked_pair_and_overtakes(self):
        for regime in REGIMES:
            w = Corridor(make_case(regime, 4100))
            self.assertEqual(len(w.cars), len(w.game.models))
            self.assertTrue(any(m.max_shift > 0 and len(m.history) == 9 for m in w.game.models.values()))
            releases = []
            while not w.done:
                w.cycle(BASE)
                if w.locked and w.locked.start == w.now-.5:
                    releases.append((w.trace[-1][2], w.locked.target))
            if regime == "S2":
                self.assertTrue(300. <= releases[0][0] < 400.)
                self.assertEqual(w.changes, 1)
            if regime == "S3":
                self.assertEqual([lane for _, lane in releases], list(LANES[1:]))
            self.assertTrue(measure(w.trace).safe)
            self.assertAlmostEqual(w.ego.s, ROAD)

    def test_infeasibility_and_fsm_abort(self):
        w = Corridor(make_case("S3", 4100))
        # A suddenly occupied target before entry must cancel the locked merge.
        for _ in range(3):
            w.cycle(BASE)
        original = w.locked
        self.assertEqual(w.fsm.state, LaneChangeState.EXECUTION)
        w.cars = tuple(replace(c, car=w.ego) if c.vid == 3 else c for c in w.cars)
        w.cycle(BASE)
        self.assertEqual(w.aborts, 1)
        self.assertEqual(w.fsm.state, LaneChangeState.COOLDOWN)
        self.assertEqual(w.locked.duration, 2.25)
        np.testing.assert_allclose(original.at(1.5), w.locked.at(1.5))
        for _ in range(5):
            w.cycle(BASE)
        self.assertAlmostEqual(w.y, LANES[0])

        # Inside the optimization buffer but outside the hard threshold.
        w = Corridor(make_case("S2", 4100))
        ahead = Car(w.ego.s+LENGTH+GAP+2., w.ego.v)
        w.cars = (replace(w.cars[0], car=ahead, free_speed=ahead.v), *w.cars[1:])
        w.cycle(BASE)
        self.assertEqual(w.fallbacks, 1)
        self.assertTrue(-3. <= w.ego.a < 0.)
        self.assertTrue(measure(w.trace).safe)

    def test_prefix(self):
        worlds = [Corridor(make_divergent_case(2100, b)) for b in BRANCHES]
        for w in worlds:
            self.assertEqual(w.history, worlds[0].history)
            self.assertEqual(len(w.history), 9)
            for _ in range(16):
                w.cycle(BASE)
        for w in worlds[1:]:
            self.assertEqual(w.trace, worlds[0].trace)
            self.assertEqual(w.cars, worlds[0].cars)
        for w in worlds:
            w.cycle(BASE)
        self.assertEqual(len({w.cars for w in worlds}), 3)

    def test_balanced_reproducible_reset(self):
        def sequence():
            env = MultiLaneWeightEnv()
            result = []
            for i in range(14):
                env.reset(seed=321 if i == 0 else None)
                result.append(env.world.case.branch or env.world.case.regime)
            return result
        order = sequence()
        self.assertEqual(order, sequence())
        for i in (0, 7):
            self.assertCountEqual(order[i:i+7], REGIMES+BRANCHES)

    def test_reward_from_physics(self):
        env = MultiLaneWeightEnv()
        env.reset(options={"case": make_divergent_case(4100, BRANCHES[1])})
        prev = np.zeros(3)
        for action in (np.array([1., -.4, -.8]), np.array([-.6, 1., .2])):
            old = env.world.ego
            _, reward, *_ = env.step(action)
            tr = np.asarray(env.world.trace[-2:])
            check = measure(tr, 1)
            dt, v, a = tr[:, 1], tr[:, 3], tr[:, 4]
            j = np.diff(a, prepend=old.a)/.5
            expected = dt@((v+.5*a*dt-DES)/4-.65*j*j-.045*a*a)
            expected += .35*(env.world.ego.v-old.v)-.005*np.sum((action-prev)**2)
            expected -= dt.sum()*(.4*max(0., 8-check.gap)**2+max(0., 3.2-check.ttc)**2)
            self.assertAlmostEqual(reward, expected)
            prev = action

    def test_oscillation_and_release(self):
        for case in [make_case(r, 4100) for r in REGIMES]+[make_divergent_case(4100, b) for b in BRANCHES]:
            w = Corridor(case)
            scripted = [c.vid for c in w.cars if not c.driver]
            leader = next(c for c in w.cars if c.idx == w.idx and not c.driver)
            if case.branch:
                self.assertTrue(23. <= leader.car.s-w.ego.s-LENGTH <= 27.)
            speeds = []
            while not w.done:
                w.cycle(BASE)
                speeds.append(w.cars[leader.vid].car.v)
                for i in scripted:
                    self.assertTrue(-2.2 <= w.cars[i].car.a <= 1.8)
            self.assertGreater(np.ptp(speeds[:16 if case.branch else 36]), 2.)
            if case.branch == BRANCHES[0]:
                self.assertAlmostEqual(speeds[-1], 30.5)
            elif case.branch == BRANCHES[1]:
                self.assertGreater(np.ptp(speeds[24:60]), 3.)
            elif case.branch == BRANCHES[2]:
                tr = np.asarray(w.trace)
                self.assertLess(tr[16, 32], tr[16, 2])
                self.assertGreater(tr[26, 32], tr[26, 2])
                self.assertEqual(w.idx, 2)

    def test_bottleneck_damping(self):
        traces = []
        for action in ([-1, 1, 1], [1, -1, -1]):
            w = Corridor(make_divergent_case(4100, "platoon_bottleneck"))
            while w.now < 30.:
                w.cycle(weights(action))
            tr = np.asarray(w.trace)
            traces.append((tr[16:, 3].mean(), np.sqrt(np.mean((np.diff(tr[15:, 4])/.5)**2))))
        self.assertLess(abs(traces[0][0]-traces[1][0]), .5)
        self.assertLess(traces[0][1], .6*traces[1][1])

    def test_cross_fit_does_not_change_returns(self):
        import torch
        from stable_baselines3.common.buffers import RolloutBuffer
        from ppo.stage2_policy import CrossFitBuffer

        def compute(cls, bonus):
            buf = cls(32, MultiLaneWeightEnv.observation_space, MultiLaneWeightEnv.action_space,
                      device="cpu", n_envs=4)
            rng = np.random.default_rng(10)
            buf.observations[:] = rng.normal(size=buf.observations.shape)
            buf.rewards[:] = buf.observations[:, :, 0]
            buf.rewards[:, 0] += bonus
            buf.compute_returns_and_advantage(torch.zeros(4), np.ones(4))
            return buf

        raw, adjusted = compute(RolloutBuffer, 0.), compute(CrossFitBuffer, 0.)
        np.testing.assert_array_equal(raw.returns, adjusted.returns)
        self.assertFalse(np.allclose(raw.advantages, adjusted.advantages))
        changed = compute(CrossFitBuffer, 1.)
        # Worker zero cannot influence its own fitted baseline.
        np.testing.assert_allclose((changed.returns-changed.advantages)[:, 0],
                                   (adjusted.returns-adjusted.advantages)[:, 0], atol=2e-6)

    def test_env(self):
        env = MultiLaneWeightEnv()
        check_env(env, skip_render_check=True)
        self.assertEqual((GAP, TTC, CONFIG.minimum_improvement), (5., 2., .008))
        for key in range(4):
            env.reset(seed=key)
            env.action_space.seed(key)
            while not env.world.done:
                obs, reward, *_ = env.step(env.action_space.sample())
                self.assertTrue(env.observation_space.contains(obs))
                self.assertTrue(np.isfinite(reward))
                self.assertIs(env.world.fsm.config, CONFIG)
            self.assertTrue(measure(env.world.trace, subdivisions=20).safe)
            self.assertAlmostEqual(env.world.ego.s, ROAD)

    def test_cleanup_preserves_unique_manuscripts_and_deduplicates_identical_ones(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from tools.sync_and_verify_acceptance import cleanup

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("第二章", "第三章", "第四章"):
                (root / name).mkdir()
            (root / "第三章" / "第三章_1208.docx").write_bytes(b"same-manuscript")
            old_dir = root / "第三章" / "效率与权重自适应最终交付_20261202"
            old_dir.mkdir()
            (old_dir / "第三章_1208.docx").write_bytes(b"same-manuscript")
            (old_dir / "独有附录草稿.docx").write_bytes(b"unique-manuscript")
            (old_dir / "obsolete_metrics.csv").write_bytes(b"1,2,3")
            cleanup(root)
            self.assertFalse(old_dir.exists())
            self.assertEqual((root / "第三章" / "第三章_1208.docx").read_bytes(), b"same-manuscript")
            self.assertEqual((root / "第三章" / "旧版参考附件" / "独有附录草稿.docx").read_bytes(), b"unique-manuscript")
            self.assertFalse((root / "第三章" / "旧版参考附件" / "第三章_1208.docx").exists())
