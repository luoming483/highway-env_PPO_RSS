"""Interface checks only. No test starts CARLA or controls a real vehicle."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from core.headway import THESIS_MODEL
from ppo.multilane_env import weights
from simulation.planning import highway as hw
from simulation.planning.world import measure, sample
from tools.chapter4.common import OUT, SEEDS
from tools.chapter5.corridor_policy import CorridorPolicy
from tools.extension import carla_trial
from tools.thesis import transfer


class Chapter5TransferTests(unittest.TestCase):
    def test_development_holdout_and_showcase_separated(self):
        jobs, settings, arms = transfer.conditions("holdout")
        seeds = {case[1] for case in jobs}
        self.assertEqual(len(seeds), len(jobs))
        self.assertEqual(set(settings), {"nominal", "filtered_delay"})
        self.assertEqual(set(arms), {("base", -1), ("fixed", -1)} |
                         {(mode, i) for mode in ("frozen", "online") for i in SEEDS})
        for name in ("development", "showcase"):
            self.assertTrue(seeds.isdisjoint(c[1] for c in transfer.conditions(name)[0]))

    def test_interval_jerk_excludes_partial_interval_and_ignores_acceleration_sensor(self):
        times = np.r_[np.arange(31)*.05, 1.5125]
        trace = np.column_stack((times, 0*times, 23.+times**2, 200*times))
        trace[-1, 2] = 50.
        self.assertAlmostEqual(transfer.interval_jerk(trace), 2.)
        self.assertTrue(np.isnan(transfer.interval_jerk(trace[:20])))

    def test_contact_veto_and_unmatched_speeds_remain_separate_in_summary(self):
        data = []
        for seed in (1, 2):
            for mode in ("fixed", "online"):
                ok = not (seed == 2 and mode == "online")
                data.append(dict(seed=seed, mode=mode, learner=0 if mode == "online" else -1,
                                 condition="nominal", speed=20.*seed, finished=True, completed=True,
                                 collision=False, safe_finish=ok, success=ok, jerk=3., jerk_interval=.2,
                                 gap=8., ttc=4., weight_changes=0, aborts=0, sensor_contact_frames=0 if ok else 3))
        data = pd.DataFrame(data)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp)
            transfer.report(data, path, len(data))
            table = pd.read_csv(path/"summary.csv").set_index("mode")
            self.assertEqual(table.loc["online", "contact_trials"], 1)
            self.assertEqual(table.loc["online", "collisions"], 0)
            self.assertEqual(table.loc["online", "success"], 1)
            self.assertTrue((table.matched == 1).all())
            self.assertTrue((table.speed == 20.).all())
            self.assertTrue((table.jerk == .2).all())
            with self.assertRaises(ValueError):
                transfer.report(data.iloc[:-1], path, len(data))
            with self.assertRaises(ValueError):
                transfer.report(pd.concat([data, data]), path, len(data)*2)

    @unittest.skipUnless((OUT/"models"/"ppo_0.zip").is_file(), "Needs the archived actor")
    def test_numerical_transfer_log_and_actual_actor_inputs(self):
        # The archived actor is used only to verify wiring on a development case.
        case = transfer.conditions("development")[0][0]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for mode in ("base", "fixed", "frozen", "online"):
                policy = CorridorPolicy(mode, learner=0, estimator=THESIS_MODEL)
                logs, events = [], []
                result = transfer.numerical(case, "filtered_delay", policy, path, logs, events)
                stats = transfer.log_decisions(logs, events, policy, path)
                stored = json.loads((path/"decisions.json").read_text(encoding="utf8"))
                self.assertEqual(stats["plans"], len(stored["decisions"]))
                self.assertEqual(stats["actions"], len(stored["actions"]))
                self.assertGreater(stats["posterior_available"], 0)
                used = {"base": 0, "fixed": 0, "frozen": 1, "online": stats["posterior_available"]}
                self.assertEqual(stats["posterior_inputs"], used[mode])
                for i, decision in enumerate(stored["decisions"]):
                    act = stored["actions"][i//2]
                    self.assertEqual(decision["t"], i*.5)
                    self.assertEqual(act["t"], i//2)
                    self.assertEqual(len(act["obs"]), 18)
                    self.assertEqual(len(decision["posterior"]), 6)
                    self.assertAlmostEqual(sum(decision["classes"]), 1.)
                    np.testing.assert_allclose(decision["weights"], weights(act["action"]), rtol=0., atol=1.e-12)
                if mode != "online":
                    self.assertEqual(stats["weight_changes"], 0)
                trace = pd.read_csv(path/"trajectory.csv")
                audit = measure(trace.to_numpy(), subdivisions=20)
                self.assertEqual(result["safe_finish"], audit.safe and result["status"] == "finished")
                self.assertAlmostEqual(result["jerk_interval"], transfer.interval_jerk(trace))
                with self.assertRaises(ValueError):
                    transfer.log_decisions(logs, events[1:], policy, path)
                with self.assertRaises(ValueError):
                    transfer.log_decisions(logs, [dict(events[0], t=-1.), *events[1:]], policy, path)

    def test_private_carla_adapter_forwards_policy_and_contacts_veto_success(self):
        # Exercise only the call contract and postprocessing. A stub replaces
        # the physical fleet and a single synthetic row represents its tick.
        case = transfer.conditions("development")[0][0]
        initial = hw.warmup(*case[2:])[-1][1]
        first = sample(0., initial, hw.STAY)
        logs, events, policy = [], [], CorridorPolicy("base", estimator=THESIS_MODEL)
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(carla_trial, "Fleet") as constructor,
              patch.object(carla_trial, "run") as run):
            fleet = constructor.return_value
            fleet.start.return_value = initial
            fleet.initial_row = first
            fleet.frame, fleet.frames, fleet.contacts = 11, 0, [11, 12]
            fleet.log = [tuple(0. for _ in carla_trial.LOG)]
            run.return_value = (dict(status="finished", completed=True, speed=23., order="before",
                                     aborts=0, jerk=.1, time=.05), [first])
            result = carla_trial.evaluate(None, None, None, case, hw.THESIS, Path(tmp), False,
                                          "dual", cost_policy=policy, plan_log=logs, events=events)
            forwarded = run.call_args.kwargs
            self.assertIs(forwarded["cost_policy"], policy)
            self.assertIs(forwarded["plan_log"], logs)
            self.assertIs(forwarded["events"], events)
            self.assertIs(forwarded["refinement"], transfer.DUAL)
            self.assertEqual(forwarded["experiment"].config, transfer.CONDITIONS["filtered_delay"])
            self.assertIs(forwarded["plant"], fleet)
            fleet.flush.assert_called_once()
            fleet.close.assert_called_once()
            self.assertFalse(result["collision"])
            self.assertEqual(result["sensor_contact_frames"], 1)
            self.assertFalse(result["safe_finish"])
