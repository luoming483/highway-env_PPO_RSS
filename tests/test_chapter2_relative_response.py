import unittest

try:
    import numpy as np
    import pandas as pd
    import scipy
except ImportError:
    pd = None


@unittest.skipIf(pd is None, "requires pandas and scipy")
class RelativeResponseTests(unittest.TestCase):
    def test_hee_tracks_cut_in_identity_and_has_no_future_dependency(self):
        from adapters.hee import cutin_lead_accel, FPS

        f = np.arange(65)
        rng = np.random.default_rng(1218)
        for accel in rng.uniform(-3., 2., 30):
            t = (f-35)/FPS
            lead = pd.DataFrame(dict(objectid=3, frameid=f, lane=np.where(f < 35, 1, 2),
                                     s=150.+25*t+.5*accel*t*t))
            lead.loc[f > 35, "s"] += rng.normal(0, 10, (f > 35).sum())
            both = pd.concat([lead, lead.assign(objectid=2, s=100.+10*t)])
            indexed = both.set_index(["objectid", "frameid"])
            self.assertAlmostEqual(cutin_lead_accel(indexed, 3, 35), accel)
        self.assertIsNone(cutin_lead_accel(indexed.drop(index=(3, 9)), 3, 35))
        indexed.loc[(3, 17), "lane"] = 0
        self.assertIsNone(cutin_lead_accel(indexed, 3, 35))

    def test_us101_cutoff_includes_smoothing_support(self):
        from scipy.signal import savgol_filter
        from adapters.ngsim import cutin_lead_accel, FT

        f = np.arange(60)
        t = (f-35)*.1
        pos = (200.+20.*t-.5*t*t)/FT
        for perturb in (0., -3., 40.):
            y = savgol_filter(pos+perturb*np.maximum(0, f-35), 11, 2)
            indexed = pd.DataFrame(dict(Vehicle_ID=1, Frame_ID=f, Global_Time=100*f,
                                        Local_Y=y)).set_index(["Vehicle_ID", "Frame_ID"])
            self.assertAlmostEqual(cutin_lead_accel(indexed, 1, 35), -1.)
        self.assertIsNone(cutin_lead_accel(indexed.drop(index=(1, 15)), 1, 35))

    def test_receding_but_slowing_leader_and_missing_history(self):
        from core.behavior import Belief, Following
        from core.cutin import ResponseFit
        from tools.chapter2.relative_response import responses

        fit = ResponseFit(.21, .34, .67, .0175, .8)
        state = Following(27., 29., 45.)
        slowing = responses(fit, state, Belief(), 0., -2.)
        absent = responses(fit, state, Belief(), 0., None)
        self.assertLess(slowing["measured_middle"], state.speed)
        self.assertGreater(slowing["coast_middle"], state.speed)
        self.assertTrue(absent["fallback"])
        self.assertEqual(absent["measured_middle"], absent["coast_middle"])
        self.assertAlmostEqual(slowing["closing_only_middle"], 27.+.8*.21)
        self.assertGreaterEqual(slowing["measured_short"], slowing["measured_middle"])
        self.assertGreaterEqual(slowing["measured_middle"], slowing["measured_long"])

    def test_held_video_and_audit_values_cannot_tune_predictions(self):
        from core.behavior import Belief, Following
        from core.cutin import ResponseFit
        from tools.chapter2.relative_response import prepare, leave_video_out

        fit, prior = ResponseFit(.21, .34, .67, .0175, .8), Belief()
        events, obs = [], []
        for vid in (1, 2, 3):
            for i in range(6):
                key = dict(video=vid, rear=i, leader=20+i, frame=100)
                events.append(dict(**key, length=4.8, gap=16.+5*i, cv=26., target=25.+i*.4,
                                   carry=26., recent=0., lead_speed=24.+i, short=.2, middle=.5, long=.3))
                obs.append(dict(**key, observed=i*.4-1., audit_now=26., audit_future=25.))
        data = prepare(pd.DataFrame(events), pd.DataFrame(obs), fit, prior)
        base, logs = leave_video_out(data, prior)
        held = data.video.eq(2)
        data.loc[held, "target"] = 37.
        data["audit_future"] = 5.
        data["audit_now"] = 1.
        new, altered = leave_video_out(data, prior)
        self.assertEqual(logs[1], altered[1])
        self.assertEqual(logs[1]["training_videos"], "1|3")
        exclude = ["target", "audit_now", "audit_future"]
        pd.testing.assert_frame_equal(base.loc[held].drop(columns=exclude), new.loc[held].drop(columns=exclude))
        for r in new.loc[held].itertuples():
            direct = fit.speed(Following(r.cv, r.lead_speed, r.gap), Belief(weights=(.2, .5, .3)),
                               0., r.lead_accel, shortfall_only=True, interaction_scale=logs[1]["measured"])
            self.assertAlmostEqual(r.measured, direct)
