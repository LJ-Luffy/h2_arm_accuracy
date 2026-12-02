"""CSV 时基、失跟与 STL 格式边界的回归测试。"""
import csv
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2_accuracy.io_utils import (extract_visits, markley_mean, read_events,
                                  read_joints, read_mocap)
from h2_accuracy.stl_utils import stl_stats


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="h2_parser_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def csv(self, name, rows):
        path = self.root / name
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            csv.writer(stream).writerows(rows)
        return path

    def motive(self, *, units="Meters", rate="59.94", rotation="Quaternion", empty_id=False):
        meta = ["Format Version", "1.23", "Rotation Type", rotation,
                "Length Units", units, "Coordinate Space", "Global"]
        if rate is not None:
            meta += ["Export Frame Rate", rate]
        # Raw markers and both styles of constraints must never become RB poses.
        blocks = [("Marker", "free", "XYZ", ["Position"] * 3),
                  ("Rigid Body", "hand", "XYZWXYZ", ["Rotation"] * 4 + ["Position"] * 3),
                  ("Marker Constraint", "hand:M1", "XYZ", ["Position"] * 3),
                  ("Rigid Body Marker", "hand:M2", "XYZ", ["Position"] * 3)]
        types, names, groups, axes = [], [], [], []
        for kind, name, ax, group in blocks:
            types.extend([kind] * len(ax))
            names.extend([name] * len(ax))
            groups.extend(group)
            axes.extend(ax)
        result = [meta, [], ["", "", *types], ["", "", *names],
                  ["", "", *([""] * len(axes) if empty_id else ["1"] * len(axes))],
                  ["", "", *groups], ["Frame", "Time (Seconds)", *axes], []]
        for i in range(3):
            result += [[100 + i, 7.25 + i / 59.94, 90, 91, 92,
                        0, 0, 0, (-1)**i, 100, 200, -300, 1, 2, 3, 4, 5, 6]]
        return result

    def test_motive_bom_blanks_marker_types_units_and_fractional_rate(self):
        for unit, scale in [("Meters", 1), ("Centimeters", .01), ("Millimeters", .001)]:
            with self.subTest(unit=unit):
                data = read_mocap(self.csv("take.csv", self.motive(units=unit)))
                np.testing.assert_allclose(data.position[0], np.array([100, 200, -300]) * scale)
                self.assertEqual(data.rigid_body, "hand")
                self.assertAlmostEqual(data.period_s, 1 / 59.94)
                self.assertEqual(data.time[0], 7.25)
                np.testing.assert_allclose(markley_mean(data.quaternion), [0, 0, 0, 1])

    def test_motive_empty_id_layer_and_missing_rate(self):
        data = read_mocap(self.csv("take.csv", self.motive(rate=None, empty_id=True)))
        self.assertAlmostEqual(data.period_s, 1 / 59.94)
        self.assertEqual(data.rigid_body, "hand")

    def test_motive_untracked_fields_kept_on_original_time_axis(self):
        rows = self.motive()
        rows[-2][5:12] = [""] * 7
        data = read_mocap(self.csv("take.csv", rows))
        self.assertEqual(len(data.time), 3)
        self.assertTrue(np.isnan(data.position[1]).all())
        self.assertTrue(np.isnan(data.quaternion[1]).all())

    def test_motive_reports_euler_unknown_body_and_bad_rate(self):
        cases = [(dict(rotation="Euler XYZ"), None, "Quaternion"),
                 (dict(), "absent", "候选"), (dict(rate="0"), None, "帧率"),
                 (dict(rate="nan"), None, "帧率"), (dict(rate="bad"), None, "帧率")]
        for kwargs, name, error in cases:
            with self.subTest(kwargs=kwargs, body=name):
                with self.assertRaisesRegex(ValueError, error):
                    read_mocap(self.csv("take.csv", self.motive(**kwargs)), name)

    def test_simplified_multi_body_selects_before_timestamp_validation(self):
        path = self.csv("vrpn.csv", [["time_s", "x_m", "y_m", "z_m", "rigid_body"],
                                     [4, 1, 2, 3, "hand"], [4, 9, 9, 9, "other"],
                                     [4.01, 2, 3, 4, "hand"], [4.01, 8, 8, 8, "other"]])
        with self.assertRaisesRegex(ValueError, "候选"):
            read_mocap(path)
        data = read_mocap(path, "hand")
        self.assertEqual(data.rigid_body, "hand")
        np.testing.assert_allclose(data.position, [[1, 2, 3], [2, 3, 4]])
        with self.assertRaisesRegex(ValueError, "候选"):
            read_mocap(path, "absent")

    def test_simplified_invalid_headers_and_short_rows(self):
        cases = [([["time_s", "x_m", "y_m", "z_m", "x_m"]], "表头"),
                 ([["time_s", "y_m", "z_m"]], "表头"),
                 ([["time_s", "x_m", "y_m", "z_m", "qx"]], "同时"),
                 ([["time_s", "x_m", "y_m", "z_m", "rigid_body"], [0, 1, 2, 3]], "刚体名"),
                 ([["time_s", "x_m", "y_m", "z_m"], ["bad", 1, 2, 3]], "时间戳")]
        for rows, message in cases:
            with self.subTest(rows=rows):
                with self.assertRaisesRegex(ValueError, message):
                    read_mocap(self.csv("simple.csv", rows))

    def test_duplicate_and_nonfinite_timestamps_rejected_all_streams(self):
        for times in ([1, 1], [1, float("nan")], [1, float("inf")], [2, 1]):
            with self.subTest(times=times):
                mocap = self.csv("m.csv", [["time_s", "x_m", "y_m", "z_m"],
                                            *[[t, 1, 2, 3] for t in times]])
                joints = self.csv("j.csv", [["time_s", *[f"q{i}" for i in range(1, 8)]],
                                             *[[t, *([0] * 7)] for t in times]])
                events = self.csv("e.csv", [["time_s", "stage", "point_id", "trial", "event"],
                                             *[[t, "calib", f"K{i}", 1, "arrived"]
                                               for i, t in enumerate(times)]])
                for reader, path in [(read_mocap, mocap), (read_joints, joints), (read_events, events)]:
                    with self.assertRaisesRegex(ValueError, "时间戳"):
                        reader(path)

    def test_exact_half_open_boundary_roundoff_for_mocap_and_joints(self):
        mocap = self.csv("m.csv", [["time_s", "x_m", "y_m", "z_m", "rigid_body"],
                                    [.3, 1, 0, 0, "hand"], [.4, 2, 0, 0, "hand"],
                                    [.5, 1000, 0, 0, "hand"]])
        joints = self.csv("j.csv", [["time_s", *[f"q{i}" for i in range(1, 8)]],
                                    [.3, *([1] * 7)], [.4, *([2] * 7)], [.5, *([1000] * 7)]])
        events = self.csv("e.csv", [["time_s", "stage", "point_id", "trial", "event"],
                                    [.1, "calib", "K1", 1, "arrived"]])
        visit, = extract_visits(mocap, events, joints, settle_s=.2, window_s=.2)
        np.testing.assert_allclose(visit.position, [1.5, 0, 0])
        np.testing.assert_allclose(visit.q, [1.5] * 7)
        np.testing.assert_allclose(visit.joint_samples, [[1] * 7, [2] * 7])
        self.assertIsNone(visit.mean_rotation_matrix)
        self.assertEqual(visit.n_frames, 2)
        self.assertEqual(visit.rigid_body, "hand")

    def test_mean_rotation_preserves_lever_arm_effect_of_small_jitter(self):
        angle = np.deg2rad(5)
        rows = [["time_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"],
                [1, 1, 2, 3, 0, 0, np.sin(angle/2), np.cos(angle/2)],
                [1.1, 1, 2, 3, 0, 0, -np.sin(angle/2), np.cos(angle/2)],
                [1.2, 9, 9, 9, 0, 0, 1, 0]]
        events = self.csv("e.csv", [["time_s", "stage", "point_id", "trial", "event"],
                                    [1, "ap", "D", 1, "arrived"]])
        visit, = extract_visits(self.csv("m.csv", rows), events, settle_s=0, window_s=.2)
        np.testing.assert_allclose(visit.quaternion, [0, 0, 0, 1], atol=1e-15)
        np.testing.assert_allclose(visit.mean_rotation_matrix,
                                   np.diag([np.cos(angle), np.cos(angle), 1]), atol=1e-15)
        self.assertIsNone(visit.joint_samples)

    def test_jitter_and_partial_missing_samples_coverage(self):
        times = np.arange(100) / 100 + 10.002
        times += np.sin(np.arange(100)) * .0001
        rows = [["time_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"]]
        for i, t in enumerate(times):
            rows.append([t, 1, 2, 3, 0, 0, 0, 2] if i % 20 else [t, "", "", "", "", "", "", ""])
        joints = [["time_s", *[f"q{i}" for i in range(1, 8)]]]
        for i, t in enumerate(times):
            joints.append([t, *([""] * 7 if i % 20 == 0 else [.2] * 7)])
        event = self.csv("e.csv", [["time_s", "stage", "point_id", "trial", "event"],
                                   [10, "calib", "K1", 1, "arrived"]])
        visit, = extract_visits(self.csv("m.csv", rows), event, self.csv("j.csv", joints), settle_s=0)
        self.assertEqual(visit.n_frames, 95)
        np.testing.assert_allclose(visit.quaternion, [0, 0, 0, 1])
        np.testing.assert_allclose(visit.q, [.2] * 7)
        # Continuous 150 ms outage must fail even if the rest of the recording is valid.
        for row in rows[30:45]:
            row[1:] = [""] * 7
        with self.assertRaisesRegex(ValueError, "采样"):
            extract_visits(self.csv("m.csv", rows), event, settle_s=0)

    def test_markley_sign_and_large_finite_nonunit_quaternions(self):
        expected = np.array([1., 2., -3., 4.]) / np.sqrt(30)
        mean = markley_mean([expected * 1e300, -expected * 3, expected * .5])
        np.testing.assert_allclose(mean, expected, atol=1e-15)
        for invalid in ([[0, 0, 0, 0]], [[np.nan, 0, 0, 1]], [[0, 0, 0, 1e-10]], []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                markley_mean(invalid)

    def test_event_and_joint_bad_fields(self):
        header = ["time_s", "stage", "point_id", "trial", "event"]
        for row in ([0, "calib", "", 1, "arrived"], [0, "calib", "K", "1.5", "arrived"],
                    [0, "calib", "K", 0, "arrived"], [0, "calib", "K", 1, "initial"],
                    [0, "calib", "K", 1]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                read_events(self.csv("e.csv", [header, [], row]))
        with self.assertRaisesRegex(ValueError, "重复到位"):
            read_events(self.csv("e.csv", [header, [0, "calib", "K", 1, "arrived"],
                                           [5, "calib", "K", 1, "arrived"]]))
        with self.assertRaisesRegex(ValueError, "q1"):
            read_joints(self.csv("j.csv", [["time_s", *[f"q{i}" for i in range(1, 8)]],
                                           [0, "bad", 0, 0, 0, 0, 0, 0]]))


class STLTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="h2_stl_")
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "test.stl"
        self.ascii = ("SOLID test\nFACET NORMAL 0 0 1\nOUTER LOOP\n"
                      "VERTEX 1e-3 -2E+0 0\nVERTEX 1.001 -2 0\nVERTEX .001 -1 0\n"
                      "ENDLOOP\nENDFACET\nENDSOLID test\n")
        self.binary = (struct.pack("<80sI", b"solid deliberately binary", 1)
                       + struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0))

    def test_solid_prefixed_binary_is_binary(self):
        self.path.write_bytes(self.binary)
        result = stl_stats(self.path, .001)
        self.assertEqual(result["triangles"], 1)
        np.testing.assert_allclose(result["size"], [.001, .001, 0])
        np.testing.assert_allclose(result["surface_centroid"], [1/3000, 1/3000, 0])

    def test_ascii_case_and_scientific_notation(self):
        self.path.write_text(self.ascii)
        result = stl_stats(self.path)
        np.testing.assert_allclose(result["size"], [1, 1, 0])
        np.testing.assert_allclose(result["surface_centroid"], [.001 + 1/3, -5/3, 0])

    def test_truncated_binary_and_ascii_structure_rejected(self):
        corrupt = [self.binary[:-1], self.binary + b"junk",
                   self.ascii.replace("ENDLOOP\n", "").encode(),
                   self.ascii.replace("ENDSOLID test\n", "").encode(),
                   self.ascii.replace("OUTER LOOP", "garbage").encode(),
                   self.ascii.replace("ENDFACET", "FACET NORMAL 0 0 1").encode()]
        for contents in corrupt:
            with self.subTest(contents=contents[:40]):
                self.path.write_bytes(contents)
                with self.assertRaises(ValueError):
                    stl_stats(self.path)

    def test_empty_degenerate_nonfinite_and_extreme_meshes_rejected(self):
        examples = ["solid\nendsolid\n", self.ascii.replace("1.001", ".001").replace("-1 0", "-2 0"),
                    self.ascii.replace("1.001", "nan"),
                    self.ascii.replace("1.001", "1e300").replace("-1 0", "1e300 0")]
        for contents in examples:
            with self.subTest(contents=contents):
                self.path.write_text(contents)
                with self.assertRaises(ValueError):
                    stl_stats(self.path)
        self.path.write_text(self.ascii)
        for scale in (0, -1, np.inf, np.nan):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                stl_stats(self.path, scale)


if __name__ == "__main__":
    unittest.main()
