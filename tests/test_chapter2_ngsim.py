import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.chapter2 import fetch_us101

try:
    import pandas as pd
except ImportError:
    pd = None


class AcquisitionTests(unittest.TestCase):
    def test_verified_download_reuse_and_bad_blob(self):
        digest = hashlib.sha1(b"blob 3\0abc").hexdigest()
        with TemporaryDirectory() as tmp, patch.object(fetch_us101, "ARCHIVES", {"test": (3, digest)}):
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                fetch_us101.acquire(root)
            with patch.object(fetch_us101, "urlopen", return_value=BytesIO(b"bad")):
                with self.assertRaises(ValueError):
                    fetch_us101.acquire(root, download=True)
            self.assertFalse(list(root.iterdir()))
            with patch.object(fetch_us101, "urlopen", return_value=BytesIO(b"abc")) as get:
                path = fetch_us101.acquire(root, download=True)["test"]
                fetch_us101.acquire(root, download=True)
                get.assert_called_once()
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                fetch_us101.acquire(root, download=True)
            self.assertEqual(path.read_bytes(), b"bad")


@unittest.skipIf(pd is None, "requires pandas")
class WindowTests(unittest.TestCase):
    def data(self, crossing=False):
        from adapters.ngsim import COLUMNS
        rows = []
        for f in range(100):
            rows.extend([
                (1, f, 100*f, 3*f, 10, 2, 2, 3 if crossing and f >= 70 else 2),
                (2, f, 100*f, 3*f+90, 20, 2, 2, 0),
                (3, f, 100*f, 3*f+50, 15, 2, 1 if f < 70 else 2, 0),
            ])
        return pd.DataFrame(rows, columns=COLUMNS)

    def test_bumper_gap_units_and_isolation(self):
        from adapters.ngsim import extract, FT, after_boundary
        df = self.data()
        w, = extract(df)
        self.assertEqual((w.frame, len(w.history)), (60, 10))
        self.assertAlmostEqual(w.current.speed, 30 * FT)
        self.assertAlmostEqual(w.current.gap, 70 * FT)
        df.loc[(df.Frame_ID == 76) & (df.Vehicle_ID == 1), "Local_Y"] += 2
        other, = extract(df)
        self.assertEqual(other.history, w.history)
        self.assertEqual(other.current, w.current)
        self.assertNotEqual(other.target_speed, w.target_speed)
        self.assertTrue(after_boundary(df, 50).empty)

    def test_gaps_and_lane_switches_break_history(self):
        from adapters.ngsim import extract
        df = self.data()
        self.assertFalse(list(extract(df.loc[df.Frame_ID != 50])))
        df.loc[df.Frame_ID == 50, "Lane_ID"] = 1
        self.assertFalse(list(extract(df)))

    def test_cut_in_requires_observed_crossing(self):
        from adapters.ngsim import cut_ins, FT
        df = self.data(True)
        w, = cut_ins(df)
        self.assertEqual((w.vehicle, w.leader, w.frame), (1, 3, 70))
        self.assertAlmostEqual(w.current.gap, 35 * FT)
        self.assertAlmostEqual(w.current.lead_speed, 30 * FT)
        self.assertAlmostEqual(w.history[-1][0].gap, 70 * FT)
        df.loc[df.Vehicle_ID == 3, "Lane_ID"] = 2
        self.assertFalse(list(cut_ins(df)))

    def test_cut_in_smoothed_observation_cutoff(self):
        import numpy as np
        from scipy.signal import savgol_filter
        from adapters.ngsim import cut_ins

        def smoothed(change):
            df = self.data(True)
            df["Local_Y"] = df.Local_Y.astype(float)
            future = (df.Vehicle_ID == 1) & (df.Frame_ID > 70)
            df.loc[future, "Local_Y"] += change*(df.Frame_ID[future]-70)
            df["Local_Y"] = df.groupby("Vehicle_ID").Local_Y.transform(
                lambda x: savgol_filter(x, 11, 2))
            return df

        base, = cut_ins(smoothed(0.), causal=True)
        for change in np.random.default_rng(18).uniform(-.5, .5, 20):
            df = smoothed(change)
            alternative, = cut_ins(df, causal=True)
            offline, = cut_ins(df)
            self.assertEqual(alternative.current, base.current)
            self.assertEqual(alternative.history, base.history)
            self.assertNotAlmostEqual(alternative.target_speed, base.target_speed)
            self.assertNotAlmostEqual(offline.current.speed, base.current.speed)

    def test_extrapolate_new_leader_and_reject_missing_history(self):
        from adapters.ngsim import cut_ins, FT
        df = self.data(True)
        new = df.Vehicle_ID == 3
        df.loc[new, "Local_Y"] += df.Frame_ID[new]-70
        window, = cut_ins(df, causal=True)
        self.assertAlmostEqual(window.current.lead_speed, 40*FT)
        self.assertAlmostEqual(window.current.gap, 35*FT)
        incomplete = df[~(new & df.Frame_ID.eq(60))]
        self.assertFalse(list(cut_ins(incomplete, causal=True)))
