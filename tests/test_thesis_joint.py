"""Regression checks for the model used by the manuscript and its controls."""
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core.behavior import Following, credible_belief, group_headways
from core.headway import SHARED, THESIS_MODEL
from simulation.planning import highway as hw
from simulation.planning.calibrated import calibration
from simulation.planning.world import measure
from tools.chapter3.run_experiment import cases
from tools.thesis import joint


class JointTests(unittest.TestCase):
    def test_profiles_and_lock_do_not_use_holdout(self):
        self.assertTrue(set(joint.SEEDS["development"]).isdisjoint(joint.SEEDS["holdout"]))
        keys = {batch: [c[1] for start in starts for c in cases(40, start)]
                for batch, starts in joint.STARTS.items()}
        self.assertEqual(len(set(keys["development"]+keys["holdout"])), 640)
        for model in joint.finalists().values():
            self.assertEqual(model.prior.headways, SHARED.prior.headways)
        with TemporaryDirectory() as tmp, patch.object(joint, "PROFILE", Path(tmp)/"profile.json"):
            saved = json.loads(json.dumps(joint.protocol()))
            saved.update(winner="a", selected=saved["development"]["a"].copy())
            joint.PROFILE.write_text(json.dumps(saved), encoding="utf8")
            self.assertEqual(joint.verified_model(), THESIS_MODEL)
            saved["selected"]["sigma"] = .35
            joint.PROFILE.write_text(json.dumps(saved), encoding="utf8")
            with self.assertRaises(ValueError):
                joint.verified_model()

    def test_first_decision_and_controlled_posterior(self):
        case = next(c for c in cases(40, 2410000) if c[1] == 2430011)
        history = hw.warmup(*case[2:])
        decisions = {}
        for method in (hw.THESIS_PRIOR, hw.THESIS, hw.THESIS_MEAN):
            logs = []
            result, rows = hw.run(history, case[-1], method, calibration(), plan_log=logs)
            self.assertTrue(result["completed"] and measure(rows, subdivisions=20).safe)
            self.assertNotIn(method, hw.METHODS)
            decisions[method] = logs[0]
            for _, raw, keep, *_ in logs:
                if method == hw.THESIS_PRIOR:
                    self.assertEqual(raw, THESIS_MODEL.prior)
                if method == hw.THESIS_MEAN:
                    self.assertEqual(keep.headways, (raw.mean,))
                else:
                    self.assertEqual(keep, credible_belief(group_headways(raw), .85))
        self.assertEqual(decisions[hw.THESIS][1], decisions[hw.THESIS_MEAN][1])
        self.assertEqual(decisions[hw.THESIS][2].headways, (1.3,.7))
        self.assertEqual(decisions[hw.THESIS][3], "KEEP")
        self.assertEqual(decisions[hw.THESIS_PRIOR][2].headways, (2.,1.3))
        self.assertEqual(decisions[hw.THESIS_PRIOR][3], "LEFT")
        with self.assertRaises(ValueError):
            hw.HighwayGame(hw.THESIS_MEAN, calibration(), support_rule=credible_belief)

    def test_thousand_rolling_histories(self):
        rng = random.Random(6035928)
        for _ in range(1000):
            history = [(Following(rng.uniform(0, 38), rng.uniform(0, 38), rng.uniform(.01,120)),
                        rng.uniform(-6., 3.)) for _ in range(rng.randint(1, 16))]
            belief = THESIS_MODEL.estimate(history)
            self.assertEqual(belief, THESIS_MODEL.estimate(history[-10:]))
            self.assertTrue(all(math.isfinite(p) and p > 0 for p in belief.weights))
            self.assertAlmostEqual(sum(belief.weights), 1.)
            grouped = group_headways(belief)
            support = credible_belief(grouped)
            selected = [dict(grouped.items())[h] for h in support.headways]
            self.assertGreaterEqual(sum(selected), .85)
            self.assertLess(sum(selected[:-1]), .85)
