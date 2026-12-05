"""Offline tests for time alignment and Motive CSV preservation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.tools.align_mocap import clock_model, motion_speed, write_aligned
from h2_accuracy.io_utils import read_mocap


class AlignMocapTests(unittest.TestCase):
    def test_recovers_constant_and_affine_clocks(self):
        dt, offset = .01, 32.143
        ref_time = np.arange(0., 790., dt)
        mocap_time = np.arange(0., 720., dt)
        rng = np.random.default_rng(872)
        pulses = np.cumsum(rng.uniform(5., 20., 72))
        amplitude, width = rng.uniform(.02, .35, len(pulses)), rng.uniform(.3, 2.5, len(pulses))

        def signal(time):
            return sum(a * np.exp(-.5*((time - p) / w)**2) for a, p, w in zip(amplitude, pulses, width))

        ref = signal(ref_time)
        for drift in (0., 90e-6):
            with self.subTest(drift=drift):
                measured = signal(offset + (1. + drift) * mocap_time)
                measured[3000:3060] = np.nan
                result = clock_model(ref, measured, dt)
                self.assertEqual(result["model"], "affine" if drift else "constant")
                self.assertAlmostEqual(result["offset_s"], offset, delta=.005)
                self.assertAlmostEqual(result["applied_drift_ppm"], drift * 1e6, delta=3.5)
                self.assertGreater(result["global_peak"]["correlation"], .99)
                self.assertLess(result["residual_rmse_ms"], 2.)

    def test_motion_speed_masks_gaps_and_keeps_speed_in_valid_sections(self):
        t = np.arange(0., 5., .01)
        p = np.column_stack([t * .1, np.zeros((len(t), 2))])
        p[180:220] = np.nan
        speed = motion_speed(t, p, .01)
        np.testing.assert_allclose(speed[30:160], .1, atol=1e-10)
        self.assertTrue(np.isnan(speed[180:220]).all())

    def test_aligned_motive_preserves_headers_and_non_time_columns(self):
        header = ("\ufeffFormat Version,1.21,Export Frame Rate,200,Length Units,Meters,Coordinate Space,Global\r\n"
                  "\r\n"
                  ",,Rigid Body,Rigid Body,Rigid Body,Marker\r\n"
                  ",,Wrist,Wrist,Wrist,Marker1\r\n"
                  ",,\"123\",\"123\",\"123\",\"42\"\r\n"
                  ",,Position,Position,Position,Marker Quality\r\n"
                  "Frame,Time,X,Y,Z,\r\n")
        original = (header + "0,0.000000,0.0250,1.1,1.2,\r\n1,0.005000,0.0350,1.2,1.2,0.90\r\n").encode()
        with TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "raw.csv", Path(tmp) / "aligned.csv"
            source.write_bytes(original)
            write_aligned(source, out, 0., 20., {"offset_s": 3.1, "scale": 1.0002})
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(out.read_bytes(), (header + "0,23.1000000,0.0250,1.1,1.2,\r\n"
                                                "1,23.1050010,0.0350,1.2,1.2,0.90\r\n").encode())
            np.testing.assert_allclose(read_mocap(out).time, [23.1, 23.105001], atol=1e-9)

    def test_ambiguous_periodic_record_requires_an_event_bound(self):
        series = np.sin(np.arange(15000) * np.pi / 100) ** 4
        with self.assertRaisesRegex(ValueError, "周期峰"):
            clock_model(series, series, .01)
        result = clock_model(series, series, .01, lag_limits=(-.2, .2))
        self.assertAlmostEqual(result["offset_s"], 0., places=5)


if __name__ == "__main__":
    unittest.main()
