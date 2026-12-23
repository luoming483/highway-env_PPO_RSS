import unittest

import pandas as pd

from simulation.planning import highway as hw
from tools.chapter3.run_experiment import cases
from tools.chapter5 import robustness as study


class RobustnessBridgeTests(unittest.TestCase):
    def test_measured_history_is_shared_and_delay_is_causal(self):
        case = next(cases(1, 50000))
        history = hw.warmup(*case[2:])
        inputs = {name: study.observed_pairs(case, history, name) for name in study.CONDITIONS}
        self.assertEqual(inputs["reference"], inputs["delay"])
        self.assertEqual(inputs["noise"], inputs["noise_delay"])
        self.assertEqual(inputs["filtered_delay"], inputs["lead_brake"])
        self.assertEqual(inputs["filtered"], inputs["filtered_delay"])
        self.assertNotEqual(inputs["reference"], inputs["noise"])
        self.assertNotEqual(inputs["noise"], inputs["filtered"])
        self.assertNotIn(hw.WITH_CAUSAL_RESPONSE, study.METHODS)
        with self.assertRaises(ValueError):
            study.protocol(hw.OURS)

    def test_replayed_abort_is_a_failure_even_when_prefix_is_safe(self):
        case = study.replay_cases()[0]
        history = hw.warmup(*case[2:])
        pairs = study.observed_pairs(case, history, "noise_delay")
        results = []
        for method in (hw.UNIFIED, hw.RECALIBRATED):
            posterior = study.estimator(method).estimate(pairs)
            row = study.trial(case, history, "noise_delay", "dual", method, posterior)
            self.assertEqual(tuple(map(float, row["raw_p0"].split("|"))), posterior.weights)
            results.append(row)
        old, new = results
        self.assertTrue(old["success"])
        self.assertEqual(new["status"], "no_verified_path")
        self.assertTrue(new["last_abort"] and new["early_stop"] and new["abort_scene"])
        self.assertFalse(new["collision"] or new["ttc_fail"] or new["gap_fail"])
        self.assertFalse(new["last_path_verified"] or new["success"] or new["safe_finish"])
        self.assertIsNone(new["speed"])
        self.assertLess(new["distance"], hw.ROAD)

    def test_every_pair_counted_and_incomplete_traces_excluded_from_trip_metrics(self):
        case = next(cases(1, 210000))
        frame = pd.DataFrame(study.run_case((case, hw.RECALIBRATED)))
        tables = study.reports(frame, hw.RECALIBRATED, [case[1]])
        self.assertEqual(len(frame), 2*len(study.CONDITIONS)*len(study.VARIANTS))
        self.assertEqual(len(tables["paired"]), len(frame)//2)
        self.assertEqual(len(tables["stops"]), tables["summary"].early_stops.sum())
        self.assertGreater(len(tables["stops"]), 0)
        reference = tables["paired"].query("condition == 'reference' and variant == 'original'").iloc[0]
        self.assertTrue(reference.intent_changed)
        self.assertTrue(reference.both_finished)
        unfinished = tables["paired"].query("not both_finished")
        self.assertTrue(unfinished[["delta_speed", "delta_jerk", "delta_braking"]].isna().all().all())
        for broken in (frame.iloc[:-1], pd.concat([frame, frame.iloc[:1]]),
                       frame[frame.condition != "delay"]):
            with self.assertRaises(ValueError):
                study.reports(broken, hw.RECALIBRATED, [case[1]])
