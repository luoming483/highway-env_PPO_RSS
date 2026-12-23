"""Deterministic video isolation checks independent of local HEE files."""
import unittest

try:
    import numpy as np
    import pandas as pd
    import scipy
except ImportError:
    pd = None


@unittest.skipIf(pd is None, "requires pandas and scipy")
class TransferTests(unittest.TestCase):
    @staticmethod
    def events():
        rng = np.random.default_rng(20261218)
        rows = []
        for video in range(4):
            for rear in range(8):
                speed = rng.uniform(25., 30.)
                change = rng.uniform(-2., 2.)
                rows.append(dict(video=video, rear=rear, leader=rear+20, frame=50, length=4.8,
                                 cv=speed, target=speed+.4*change, recent=rng.normal(),
                                 posterior=speed+.7*change, prior=speed+.3*change,
                                 transfer=speed+change, transfer_prior=speed+.5*change,
                                 short=.6, middle=.3, long=.1,
                                 v_short=speed+1., v_middle=speed, v_long=speed-1.,
                                 new_short=speed+2., new_middle=speed, new_long=speed-2.))
        return pd.DataFrame(rows)

    def test_known_scale_and_group_boundaries(self):
        from tools.chapter2.highway_response import leave_video_out
        df = self.events()
        scored, folds = leave_video_out(df)
        self.assertEqual(len(folds), 4)
        self.assertEqual(len(df), len(scored))
        for fold in folds:
            self.assertEqual(fold["train"], 24)
            self.assertEqual(fold["test"], 8)
            self.assertNotIn(str(fold["video"]), fold["training_videos"].split("|"))
            self.assertAlmostEqual(fold["corrected_scale"], .4)
        for key in ("corrected", "lower", "upper"):
            np.testing.assert_allclose(scored[key], df.target, rtol=0., atol=1.e-12)

    def test_held_out_targets_do_not_change_any_prediction_or_range(self):
        from tools.chapter2.highway_response import leave_video_out
        data = self.events()
        expected, folds = leave_video_out(data)
        rng = np.random.default_rng(55)
        for video in data.video.unique():
            held = data.video.eq(video)
            altered = data.copy()
            altered.loc[held, "target"] = rng.uniform(10., 37., held.sum())
            predictions, logs = leave_video_out(altered)
            self.assertEqual(folds[video], logs[video])
            pd.testing.assert_frame_equal(expected.loc[held].drop(columns="target"),
                                          predictions.loc[held].drop(columns="target"))

    def test_population_control_ignores_individual_belief(self):
        from tools.chapter2.highway_response import speed_control, PROBS
        data = self.events()
        train = data.loc[data.video.ne(1)]
        test = data.loc[data.video.eq(1)].copy()
        test[PROBS] = [0., 0., 1.]
        np.testing.assert_allclose(speed_control(train, test), test.cv+.5)

    def test_style_weights_cannot_reverse_unanimous_acceleration(self):
        from tools.chapter2.highway_response import leave_video_out, STRICT_RESPONSES, PROBS
        data = self.events()
        rng = np.random.default_rng(556)
        data[PROBS] = rng.dirichlet([1., 1., 1.], len(data))
        speeds = data.cv.to_numpy()[:, None]+rng.uniform(.1, 2., (len(data), 3))
        data[STRICT_RESPONSES] = speeds
        data["transfer"] = (speeds*data[PROBS].to_numpy()).sum(axis=1)
        data["target"] = data.cv+.3*(data.transfer-data.cv)
        held = data.video.eq(0)
        data.loc[held, "target"] = data.cv[held]-1.
        scored, _ = leave_video_out(data)
        self.assertTrue((scored.scaled_min[held] > scored.cv[held]).all())
        self.assertTrue(scored.corrected.between(scored.scaled_min, scored.scaled_max).all())

    def test_reject_ambiguous_or_insufficient_splits(self):
        from tools.chapter2.highway_response import leave_video_out
        data = self.events()
        for bad in (data[data.video < 2], pd.concat([data, data.iloc[:1]]),
                    data.assign(length=4.+data.video), data.assign(video=np.nan)):
            with self.assertRaises(ValueError):
                leave_video_out(bad)
