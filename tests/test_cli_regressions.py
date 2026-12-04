"""Public command validation and a full pipeline from an unrelated copied directory."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINTS = ("inspect_model", "tools/generate_demo_data", "eval_repeatability",
               "calibrate_world_to_torso", "eval_accuracy")


class CliRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="h2_portable_")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        cls.repo = cls.work / "standalone project"
        for folder in ("scripts", "src", "config", "models"):
            shutil.copytree(ROOT / folder, cls.repo / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "meshes", "vendor", "cache"))
        cls.data = cls.work / "measurements"
        cls.call("tools/generate_demo_data", "--out", cls.data, "--tcp-link", "right_hand_link")

    @classmethod
    def call(cls, name, *args, error=False):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg"}
        env.pop("PYTHONPATH", None)
        proc = subprocess.run([sys.executable, "-B", str(cls.repo / "scripts" / f"{name}.py"),
                               *map(str, args)], cwd=cls.work, env=env,
                              text=True, capture_output=True, timeout=90)
        if error:
            if proc.returncode == 0 or "Traceback" in proc.stderr:
                raise AssertionError(f"Expected friendly failure: {proc.stdout}\n{proc.stderr}")
        elif proc.returncode:
            raise AssertionError(f"{name}: {proc.stdout}\n{proc.stderr}")
        return proc

    def arguments(self, stage, out):
        return ["--mocap", self.data / stage / "mocap.csv", "--events",
                self.data / stage / "events.csv", "--out", out]

    def test_all_help_and_friendly_errors(self):
        for name in ENTRYPOINTS:
            with self.subTest(name=name):
                self.assertIn("usage:", self.call(name, "--help").stdout)
        self.call("tools/generate_demo_data", "--out", self.work / "bad", "--seed", -1, error=True)
        self.call("tools/generate_demo_data", "--out", self.work / "bad", "--model", "absent.urdf", error=True)
        self.call("eval_repeatability", *self.arguments("rp", self.work / "bad"),
                  "--settle-s", "nan", error=True)
        for flag, invalid in (("--settle-s", .49), ("--settle-s", 3.01),
                              ("--window-s", 0), ("--window-s", 2.01)):
            self.call("eval_repeatability", *self.arguments("rp", self.work / "bad"), flag, invalid, error=True)
        self.call("calibrate_world_to_torso", *self.arguments("calib", self.work / "bad"),
                  "--joints", self.data / "calib/joints.csv", "--offset", self.data / "offset.yaml",
                  "--orientation-weight", -1, error=True)

    def test_inspection_nested_outputs_and_bad_yaml(self):
        model = self.work / "nested/model/model.yaml"
        offset = self.work / "nested/offset/offset.yaml"
        self.call("inspect_model", "--write-config", model, "--offset",
                  self.data / "offset.yaml", "--write-offset", offset)
        self.assertEqual(yaml.safe_load(model.read_text())["tcp_link"], "right_wrist_yaw_link")
        self.assertIn("T_tcp_rb", yaml.safe_load(offset.read_text()))
        bad = self.work / "invalid.yaml"
        bad.write_text("tcp_link: [unclosed\n")
        self.call("inspect_model", "--offset", bad, error=True)
        bad.write_text("[]\n")
        self.call("inspect_model", "--offset", bad, error=True)

    def test_inspect_bracket_and_four_marker_assembly(self):
        mesh = self.work / "bracket.stl"
        mesh.write_text("solid bracket\nfacet normal 0 0 1\nouter loop\n"
                        "vertex 0 0 0\nvertex 20 0 0\nvertex 0 10 0\n"
                        "endloop\nendfacet\nendsolid bracket\n")
        self.call("inspect_model", "--bracket-stl", mesh, error=True)
        source = self.work / "assembly.yaml"
        centers = [[0, 0, 0], [.062, .001, .004], [.013, .043, -.002], [-.011, .017, .031]]
        source.write_text(yaml.safe_dump({"tcp_link": "right_hand_link", "T_tcp_cad": {
            "xyz_m": [.03, -.01, .02], "quat_xyzw": [0, 0, 0, 1]}, "markers": {
                f"m{i}": {"cad_m": (np.asarray(p) + [.01, .02, -.03]).tolist(), "rb_m": p}
                for i, p in enumerate(centers)}}))
        result = self.work / "assembly-output/offset.yaml"
        proc = self.call("inspect_model", "--bracket-stl", mesh, "--bracket-unit", "mm",
                         "--offset", source, "--write-offset", result)
        self.assertIn("Bracket STL in metres", proc.stdout)
        output = yaml.safe_load(result.read_text())
        np.testing.assert_allclose(output["T_tcp_rb"]["xyz_m"], [.04, .01, -.01], atol=1e-14)
        self.assertLess(output["marker_fit"]["max_m"], 1e-14)

    def test_waypoint_structure_errors(self):
        bad = self.work / "invalid.json"
        for content in ([], {}, {"ap": [None]}, {"ap": [{"point_id": "A", "target_position_m": [1, 2]}]},
                        {"ap": [], "rp": None}, {"ap": [{"point_id": "A", "target_position_m": {}}]}):
            with self.subTest(content=content):
                bad.write_text(json.dumps(content))
                proc = self.call("eval_accuracy", *self.arguments("ap", self.work / "bad"),
                                 "--waypoints", bad, "--calibration", "unused.yaml", "--offset",
                                 self.data / "offset.yaml", error=True)
                self.assertNotIn("unused.yaml", proc.stderr)

    def test_malformed_calibration_matrix_has_friendly_error(self):
        malformed = self.work / "malformed-calibration.yaml"
        malformed.write_text(yaml.safe_dump({"calibrated": True, "T_tcp_rb": {"bad": "matrix"}}))
        proc = self.call("eval_accuracy", *self.arguments("ap", self.work / "bad-matrix"),
                         "--waypoints", self.data / "waypoints.json", "--calibration", malformed,
                         "--offset", self.data / "offset.yaml", error=True)
        self.assertIn("T_tcp_rb: expected finite 4x4 matrix", proc.stderr)

    def test_inspect_does_not_overwrite_inputs(self):
        model = self.repo / "models/h2/H2.urdf"
        before = model.read_bytes()
        self.call("inspect_model", "--write-config", model, error=True)
        self.call("inspect_model", "--offset", self.data / "offset.yaml",
                  "--write-offset", model, error=True)
        self.assertEqual(model.read_bytes(), before)
        same = self.work / "same.yaml"
        self.call("inspect_model", "--offset", self.data / "offset.yaml",
                  "--write-config", same, "--write-offset", same, error=True)

    def test_analysis_does_not_overwrite_input(self):
        out = self.work / "collision"
        out.mkdir()
        source = out / "rp_visits.csv"
        source.write_bytes((self.data / "rp/mocap.csv").read_bytes())
        before = source.read_bytes()
        self.call("eval_repeatability", "--mocap", source, "--events", self.data / "rp/events.csv",
                  "--out", out, error=True)
        self.assertEqual(source.read_bytes(), before)

    def test_isolated_three_stage_pipeline_and_provenance(self):
        # The copy contains only project sources/assets, and runs outside either repo.
        result = self.work / "portable results"
        self.call("eval_repeatability", *self.arguments("rp", result / "rp"))
        calib = result / "calib/world_to_torso_calib.yaml"
        for weight, directory in ((0, result / "position_only"), (.05, calib.parent)):
            self.call("calibrate_world_to_torso", *self.arguments("calib", directory),
                      "--joints", self.data / "calib/joints.csv", "--offset", self.data / "offset.yaml",
                      "--orientation-weight", weight)
            fit = yaml.safe_load((directory / "world_to_torso_calib.yaml").read_text())
            self.assertLess(fit["loocv_rmse_mm"], .4)
            self.assertEqual(fit["model_sha256"], hashlib.sha256(
                (self.repo / "models/h2/H2.urdf").read_bytes()).hexdigest())
            self.assertEqual(Path(fit["model_source"]), self.repo / "models/h2/H2.urdf")
        # Also exercise UTF-8 BOM in the external command target file.
        waypoints = self.work / "bom-waypoints.json"
        waypoints.write_text((self.data / "waypoints.json").read_text(), encoding="utf-8-sig")
        self.call("eval_accuracy", *self.arguments("ap", result / "ap"), "--waypoints", waypoints,
                  "--calibration", calib, "--offset", self.data / "offset.yaml")
        truth = json.loads((self.data / "truth.json").read_text())
        self.assertEqual((truth["settle_s"], truth["window_s"]), (2., 1.))
        with (result / "ap/ap_summary.csv").open() as stream:
            for row in csv.DictReader(stream):
                np.testing.assert_allclose([float(row[f"d{axis}_mm"]) for axis in "xyz"],
                                           truth["ap"][row["point_id"]]["bias_torso_mm"], atol=.15)
        for stage in ("rp", "calib", "ap"):
            record = yaml.safe_load((result / stage / "run_metadata.yaml").read_text())
            self.assertEqual(record["stage"], stage)
            self.assertEqual(record["settle_s"], 2.0)
            self.assertEqual(record["window_s"], 1)
            for source in record["inputs"].values():
                self.assertEqual(source["sha256"], hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest())
        self.assertFalse(list(self.repo.rglob("__pycache__")))

    def test_auto_selected_body_must_match_calibration(self):
        inputs = {}
        for stage, body in (("calib", "calibration_hand"), ("ap", "different_hand")):
            path = self.work / f"{stage}_named.csv"
            with (self.data / stage / "mocap.csv").open(newline="") as src, path.open("w", newline="") as dst:
                reader, writer = csv.reader(src), csv.writer(dst)
                writer.writerow([*next(reader), "rigid_body"])
                writer.writerows([*row, body] for row in reader)
            inputs[stage] = path
        out = self.work / "named_calib"
        self.call("calibrate_world_to_torso", "--mocap", inputs["calib"], "--events",
                  self.data / "calib/events.csv", "--joints", self.data / "calib/joints.csv",
                  "--offset", self.data / "offset.yaml", "--out", out)
        calib = out / "world_to_torso_calib.yaml"
        self.assertEqual(yaml.safe_load(calib.read_text())["rigid_body"], "calibration_hand")
        proc = self.call("eval_accuracy", "--mocap", inputs["ap"], "--events", self.data / "ap/events.csv",
                         "--waypoints", self.data / "waypoints.json", "--offset", self.data / "offset.yaml",
                         "--calibration", calib, "--out", self.work / "named_ap", error=True)
        self.assertIn("differs from calibration", proc.stderr)


if __name__ == "__main__":
    unittest.main()
