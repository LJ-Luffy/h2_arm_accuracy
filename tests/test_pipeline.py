"""运行 python3 -m unittest discover -s tests -v（从仓库根目录）。"""
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2_accuracy.io_utils import extract_visits, markley_mean, read_mocap
from h2_accuracy.kinematics import ArmModel, pose_fields, resolve_offset
from h2_accuracy.stl_utils import stl_stats
from h2_accuracy.calibration import fit_transform

OFFICIAL_URDF = ROOT / "models/h2/H2.urdf"
MODEL = ROOT / "models/h2/kinematics.yaml"


def run_script(name, *args, expect_error=False):
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / (name + ".py")), *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, "MPLBACKEND": "Agg"}, timeout=90)
    if expect_error:
        if not proc.returncode:
            raise AssertionError(f"{name} 应当报错，但已成功退出")
        return proc.stderr
    if proc.returncode:
        raise AssertionError(f"{name} 失败\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class ModelTests(unittest.TestCase):
    def test_real_models(self):
        q = [-.63, -.41, .36, 1.2, -.27, .37, -.53]
        official = ArmModel(OFFICIAL_URDF)
        frozen = ArmModel(MODEL)
        snapshot = yaml.safe_load(MODEL.read_text())
        self.assertEqual(ROOT / snapshot["source_urdf"], OFFICIAL_URDF)
        self.assertFalse(Path(snapshot["source_urdf"]).is_absolute())
        self.assertEqual(hashlib.sha256(OFFICIAL_URDF.read_bytes()).hexdigest(), snapshot["source_sha256"])
        self.assertEqual(len(official.joints), len(frozen.joints))
        for joint, recorded in zip(official.joints, frozen.joints):
            self.assertEqual(joint, {key: recorded[key] for key in joint})
        np.testing.assert_allclose(official.fk(np.zeros(7), "right_hand_link")[:3, 3],
                                   [.31068055, -.18276763, .09134294], atol=1e-8)
        ref = official.fk(q, "right_hand_link")
        np.testing.assert_allclose(ref[:3, 3], [.39446595, -.34561470, .02573218], atol=1e-8)
        expected_rot = Rotation.from_quat([-.53003193, .31252858, -.23078721, .75374353])
        np.testing.assert_allclose(ref[:3, :3], expected_rot.as_matrix(), atol=3e-8)
        wrist = official.fk(q)
        np.testing.assert_allclose(frozen.fk(q), wrist, atol=1e-12)
        fixed = np.linalg.inv(wrist) @ ref
        np.testing.assert_allclose(fixed[:3, 3], [.05824125, 0, -.00017221], atol=1e-10)

    def test_inspect_compare_multiple_urdfs(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_path = Path(tmp) / "old-wrist.urdf"
            identical_path = Path(tmp) / "same-as-official.urdf"
            identical_path.write_bytes(OFFICIAL_URDF.read_bytes())
            tree = ET.parse(OFFICIAL_URDF)
            old_origins = {"right_wrist_pitch_joint": "0.037994 -0.031144 0.00045104",
                           "right_wrist_yaw_joint": "0.069283 0.031045 -0.0006247"}
            for joint, xyz in old_origins.items():
                tree.find(f"./joint[@name='{joint}']/origin").set("xyz", xyz)
            tree.write(old_path)

            old, official = ArmModel(old_path), ArmModel(OFFICIAL_URDF)
            q = np.zeros(7)
            np.testing.assert_allclose(old.fk(q), official.fk(q), atol=1e-12)
            q[5] = .5
            delta_mm = np.linalg.norm(old.fk(q)[:3, 3] - official.fk(q)[:3, 3]) * 1000
            self.assertAlmostEqual(delta_mm, 20.30, places=2)
            report = run_script("inspect_model", "--compare", identical_path, old_path)
            self.assertIn(identical_path.name, report)
            self.assertIn(old_path.name, report)
            self.assertIn("right_wrist_pitch_joint.xyz", report)
            self.assertIn("right_wrist_yaw_joint.xyz", report)
            self.assertRegex(report, r"20\.(?:29|30)\d*\s*mm")
            self.assertIn("|delta|=0.00 mm", report)

    def test_variant_hand_frame_round_trip(self):
        # Reproduce the Plus fixed hand frame without a second copy of the full asset.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dexterous-hand.urdf"
            tree = ET.parse(OFFICIAL_URDF)
            hand = tree.find("./joint[@name='right_hand_joint']")
            hand.find("child").set("link", "right_hand_C_MC")
            hand.find("origin").set("rpy", "1.57 0 1.57")
            tree.find("./link[@name='right_hand_link']").set("name", "right_hand_C_MC")
            tree.write(path)
            exported = Path(tmp) / "dexterous-hand.yaml"
            run_script("inspect_model", "--urdf", path, "--write-config", exported)
            self.assertEqual(yaml.safe_load(exported.read_text())["tcp_link"], "right_hand_C_MC")
            q = [-.63, -.41, .36, 1.2, -.27, .37, -.53]
            expected = ArmModel(OFFICIAL_URDF).fk(q, "right_hand_link")
            expected[:3, :3] = expected[:3, :3] @ Rotation.from_euler("xyz", [1.57, 0, 1.57]).as_matrix()
            for source in (path, exported):
                model = ArmModel(source)
                np.testing.assert_allclose(model.fk(q), expected, atol=1e-12)
                np.testing.assert_allclose(model.fk(q, "right_hand_C_MC"), expected, atol=1e-12)

    def test_inspect_without_meshes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "robot" / "model.urdf"
            path.parent.mkdir()
            path.write_bytes(OFFICIAL_URDF.read_bytes())
            exported = Path(tmp) / "parsed.yaml"
            output = run_script("inspect_model", "--urdf", path, "--write-config", exported)
            self.assertIn("--mesh-dir", output)
            np.testing.assert_allclose(ArmModel(exported).fk(np.zeros(7)),
                                       ArmModel(path).fk(np.zeros(7)))
            missing = Path(tmp) / "absent-mesh-dir"
            error = run_script("inspect_model", "--urdf", path, "--mesh-dir", missing,
                               expect_error=True)
            self.assertIn(str(missing), error)
            self.assertNotIn("Traceback", error)

    def test_inspect_discovers_adjacent_mesh_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "robot.urdf"
            tree = ET.parse(OFFICIAL_URDF)
            for mesh in tree.findall("./link/visual/geometry/mesh"):
                mesh.set("filename", "meshes/sample.stl")
            tree.write(path)
            meshes = root / "meshes"
            meshes.mkdir()
            (meshes / "sample.stl").write_text("solid test\nfacet normal 0 0 1\nouter loop\n"
                                               "vertex 1 4 2\nvertex 3 4 2\nvertex 1 8 2\n"
                                               "endloop\nendfacet\nendsolid test\n")
            exported = root / "from-mesh.yaml"
            run_script("inspect_model", "--urdf", path, "--write-config", exported)
            geom = yaml.safe_load(exported.read_text())["visual_meshes"]["right_wrist_yaw_link"]
            self.assertEqual(geom["triangles"], 1)
            np.testing.assert_allclose(geom["size"], [2., 4., 0.])

    def test_binary_stl_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two-facets.stl"
            facets = [(0, 0, 0, 2, 0, 0, 0, 1, 0), (-1, 1, 3, 1, 1, 3, -1, 4, 3)]
            with path.open("wb") as stream:
                stream.write(struct.pack("<80sI", b"solid (binary header)", len(facets)))
                for triangle in facets:
                    stream.write(struct.pack("<12fH", 0, 0, 1, *triangle, 0))
            stats = stl_stats(path)
            self.assertEqual(stats["triangles"], 2)
            np.testing.assert_allclose(stats["min"], [-1, 0, 0])
            np.testing.assert_allclose(stats["max"], [2, 4, 3])
            np.testing.assert_allclose(stats["size"], [3, 4, 3])
            np.testing.assert_allclose(stats["surface_centroid"], [-1/12, 19/12, 9/4])

    def test_ascii_stl_centroid(self):
        with tempfile.TemporaryDirectory() as tmp:
            mesh = Path(tmp) / "triangle.stl"
            mesh.write_text("solid test\n facet normal 0 0 1\n outer loop\n"
                            "vertex -1 0 0\nvertex 2 0 0\nvertex -1 3 0\n"
                            "endloop\nendfacet\nendsolid test\n")
            stats = stl_stats(mesh)
            np.testing.assert_allclose(stats["size"], [3, 3, 0])
            np.testing.assert_allclose(stats["surface_centroid"], [0, 1, 0])

    def test_motive_take_multi_body_and_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            take = Path(tmp) / "take.csv"
            with take.open("w", newline="") as stream:
                w = csv.writer(stream)
                w.writerow(["Format Version", "1.23", "Length Units", "Millimeters",
                            "Rotation Type", "Quaternion", "Coordinate Space", "Global", "Export Frame Rate", "100"])
                w.writerow([])
                w.writerow(["", "", *(["Rigid Body"] * 14)])
                w.writerow(["", "", *(["other"] * 7), *(["hand"] * 7)])
                w.writerow(["", "", *(["1"] * 7), *(["2"] * 7)])
                groups = ["Rotation"] * 4 + ["Position"] * 3
                w.writerow(["", "", *groups, *groups])
                w.writerow(["Frame", "Time (Seconds)", *list("XYZWXYZ") * 2])
                for i in range(2):
                    w.writerow([i, i / 100, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, (-1)**i, 700, -1500, 22])
            with self.assertRaises(ValueError):
                read_mocap(take)
            data = read_mocap(take, "hand")
            np.testing.assert_allclose(data.position[1], [.7, -1.5, .022])
            np.testing.assert_allclose(markley_mean(data.quaternion), [0, 0, 0, 1])

    def test_untracked_frame_masks_position_and_optional_quaternion(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "track.csv"
            for with_quaternion in (True, False):
                with self.subTest(with_quaternion=with_quaternion):
                    fields = ["qx", "qy", "qz", "qw"] if with_quaternion else []
                    orientation = [0, 0, 0, 1] if with_quaternion else []
                    with path.open("w", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["time_s", "x_m", "y_m", "z_m", *fields, "tracked"])
                        writer.writerow([0., 1, 2, 3, *orientation, "true"])
                        writer.writerow([.01, 4, 5, 6, *orientation, "false"])
                    data = read_mocap(path)
                    np.testing.assert_allclose(data.time, [0., .01])
                    np.testing.assert_allclose(data.position[0], [1, 2, 3])
                    self.assertTrue(np.isnan(data.position[1]).all())
                    if with_quaternion:
                        np.testing.assert_allclose(data.quaternion[0], orientation)
                        self.assertTrue(np.isnan(data.quaternion[1]).all())
                    else:
                        self.assertIsNone(data.quaternion)

    def test_offset_from_four_labelled_centers(self):
        rb = np.array([[.01, .02, -.04], [0., -.043, .005],
                       [.059, .009, 0.], [-.014, .004, .036]])
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_euler("yz", [29, -42], degrees=True).as_matrix()
        mount[:3, 3] = [.034, .021, -.006]
        cad_rb = np.eye(4)
        cad_rb[:3, :3] = Rotation.from_euler("xy", [-18, 63], degrees=True).as_matrix()
        cad_rb[:3, 3] = [-.011, .002, .032]
        cad = rb @ cad_rb[:3, :3].T + cad_rb[:3, 3]
        markers = {f"M{i+1}": {"cad_m": c.tolist(), "rb_m": r.tolist()}
                   for i, (c, r) in enumerate(zip(cad, rb))}
        link, result, report = resolve_offset(dict(tcp_link="right_hand_link",
                                                  T_tcp_cad=pose_fields(mount), markers=markers))
        self.assertEqual(link, "right_hand_link")
        np.testing.assert_allclose(result, mount @ cad_rb, atol=1e-11)
        self.assertLess(report["max_m"], 1e-12)
        with self.assertRaises(ValueError):
            resolve_offset({"tcp_link": "right_wrist_yaw_link", "T_tcp_rb": {"xyz_m": [None]*3, "quat_xyzw": [0, 0, 0, 1]}})

    def test_noiseless_position_only_fit(self):
        rng = np.random.default_rng(761)
        src = rng.normal(size=(18, 3))
        rot = Rotation.from_euler("xyz", [19, 28, -149], degrees=True)
        target = rot.apply(src) + [1.3, -.33, 2.86]
        fit = fit_transform(src, target)
        np.testing.assert_allclose(fit[:3, :3], rot.as_matrix(), atol=1e-12)
        np.testing.assert_allclose(fit[:3, 3], [1.3, -.33, 2.86], atol=1e-12)

    def test_collinear_calibration_rejected(self):
        points = np.outer(np.arange(18), [1., .2, -.4])
        with self.assertRaises(ValueError):
            fit_transform(points, points + [1., 2., 3.])


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="h2_accuracy_")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.data = Path(cls.temp.name)
        run_script("tools/generate_demo_data", "--out", cls.data)
        cls.truth = json.loads((cls.data / "truth.json").read_text())

    def stage_args(self, stage):
        base = self.data / stage
        return ["--events", base / "events.csv", "--mocap", base / "mocap.csv",
                "--out", base / "results"]

    def assert_png(self, path):
        with path.open("rb") as stream:
            prefix = stream.read(24)
        self.assertEqual(prefix[:8], b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack(">II", prefix[16:24])
        self.assertGreater(min(width, height), 250)

    def test_all_three_cli_stages(self):
        run_script("inspect_model")
        run_script("eval_repeatability", *self.stage_args("rp"))
        results = self.data / "rp/results"
        summary = rows(results / "rp_summary.csv")
        self.assertEqual(len(summary), 3)
        self.assertEqual(len(rows(results / "rp_visits.csv")), 60)
        for row in summary:
            expected = self.truth["rp"][row["point_id"]]["rp_mm"]
            self.assertAlmostEqual(float(row["rp_mm"]), expected, places=5)
        self.assert_png(results / "rp_deviations.png")

        calib_result = self.data / "calib/results/world_to_torso_calib.yaml"
        run_script("calibrate_world_to_torso", *self.stage_args("calib"),
                   "--joints", self.data / "calib/joints.csv", "--model", MODEL,
                   "--offset", self.data / "offset.yaml", "--orientation-weight", .05)
        solution = yaml.safe_load(calib_result.read_text())
        estimate = np.array(solution["T_world_torso"])
        np.testing.assert_allclose(estimate, self.truth["T_world_torso"], atol=.0004)
        np.testing.assert_allclose(estimate @ solution["T_torso_world"], np.eye(4), atol=1e-10)
        for key in ["rmse_mm", "max_error_mm", "loocv_rmse_mm", "loocv_max_error_mm"]:
            self.assertGreater(solution[key], 0)
            self.assertLess(solution[key], .4)
        self.assertEqual(len(rows(calib_result.parent / "calib_residuals.csv")), 18)

        run_script("eval_accuracy", *self.stage_args("ap"), "--calibration", calib_result,
                   "--offset", self.data / "offset.yaml", "--waypoints", self.data / "waypoints.json")
        results = self.data / "ap/results"
        self.assertEqual(len(rows(results / "ap_visits.csv")), 60)
        summary = rows(results / "ap_summary.csv")
        self.assertEqual({row["point_id"] for row in summary}, set("DEF"))
        for row in summary:
            expected = self.truth["ap"][row["point_id"]]
            np.testing.assert_allclose([float(row[k]) for k in ["dx_mm", "dy_mm", "dz_mm"]],
                                       expected["bias_torso_mm"], atol=.15)
            self.assertAlmostEqual(float(row["ap_mm"]), expected["ap_mm"], delta=.15)
            self.assertAlmostEqual(float(row["rp_mm"]), expected["rp_mm"], places=5)
            self.assertAlmostEqual(float(row["center_angle_error_deg"]), .7, delta=.03)
        pairs = rows(results / "ap_distances.csv")
        self.assertEqual(len(pairs), 3)
        points = {w["point_id"]: np.array(w["target_position_m"]) * 1000
                  for w in json.loads((self.data / "waypoints.json").read_text())["ap"]}
        for pair in pairs:
            a, b = pair["point_a"], pair["point_b"]
            nominal = points[a] - points[b]
            bias_a = self.truth["ap"][a]["bias_torso_mm"]
            bias_b = self.truth["ap"][b]["bias_torso_mm"]
            expected = np.linalg.norm(nominal + bias_a - bias_b) - np.linalg.norm(nominal)
            self.assertAlmostEqual(float(pair["ad_mm"]), expected, places=6)
        self.assert_png(results / "ap_errors.png")

    def test_windows_quality_and_initial_exclusion(self):
        visits = extract_visits(self.data / "calib/mocap.csv", self.data / "calib/events.csv",
                                self.data / "calib/joints.csv", stage="calib")
        self.assertEqual(len(visits), 18)
        self.assertTrue(all(v.trial == 1 and v.n_frames == 20 for v in visits))
        points = json.loads((self.data / "waypoints.json").read_text())["calib"]
        for visit, point in zip(visits, points):
            np.testing.assert_allclose(visit.q, point["q_target_rad"], atol=1e-12)
        gap = self.data / "gap.csv"
        source = self.data / "calib/mocap.csv"
        start, window = self.truth["settle_s"], self.truth["window_s"]
        with source.open() as src, gap.open("w") as dst:
            dst.write(next(src))
            for line in src:
                if not (start + .1 * window <= float(line.split(",")[0]) <= start + .7 * window):
                    dst.write(line)
        with self.assertRaises(ValueError):
            extract_visits(gap, self.data / "calib/events.csv")


if __name__ == "__main__":
    unittest.main()
