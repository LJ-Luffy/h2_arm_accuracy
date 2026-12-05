"""System-Python control math and transport safety regression tests."""

from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2_accuracy.kinematics import ArmModel
from h2_control.model import ArmKinematics, MODEL, TAU_MAX
from h2_control.geometry import (
    MIN_CAMERA_SEPARATION_DIAMETERS, SafetyGeometry, box_gap, load_optics, marker_projection, ray_box,
)
from h2_control.ik import solve_ik
from h2_control.trajectory import MinimumJerk, plan_approach
from h2_control.controller import PrecisionController, load_config
from h2_control.experiment import (STAGES, acceptable_observation, near_target_rebound_m,
                                   read_waypoints, schedule, validate_path, waypoint_joint_bounds)
from h2_control.real import ArmFeedback, CommandGuard, RealBackend


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = ArmKinematics()
        cls.reference = ArmModel(MODEL)

    def test_fk_uses_h2_wrist(self):
        for q in np.random.default_rng(4).uniform(self.arm.lower + .3, self.arm.upper - .3, (4, 7)):
            np.testing.assert_allclose(self.arm.fk(q), self.reference.fk(q, "right_wrist_yaw_link"), atol=2e-15)
        with self.assertRaises(ValueError):
            ArmKinematics(tcp_link="r_wrist")

    def test_gravity_exact_static_rnea(self):
        for q in np.random.default_rng(1).uniform(
            self.arm.lower + 0.3, self.arm.upper - 0.3, (12, 7)
        ):
            g = [0.4, -0.6, -9.7]
            np.testing.assert_allclose(
                self.arm.gravity(q, g), self.reference.gravity_torque(q, g), atol=2e-14
            )

    def test_jacobian_finite_difference(self):
        q = np.array([-0.7, -0.5, 0.2, 0.5, -0.4, 0.1, 0.2])
        J = self.arm.jacobian(q)
        h = 1e-6
        for i in range(7):
            d = np.eye(7)[i] * h
            a, b = self.arm.fk(q + d), self.arm.fk(q - d)
            np.testing.assert_allclose(
                J[:3, i], (a[:3, 3] - b[:3, 3]) / (2 * h), atol=2e-10
            )
            np.testing.assert_allclose(
                J[3:, i],
                Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).as_rotvec() / (2 * h),
                atol=2e-10,
            )

    def test_mass_matrix_positive_definite(self):
        M = self.arm.mass_matrix([-0.6, -0.5, 0, 0.4, 0, 0, 0])
        np.testing.assert_allclose(M, M.T, atol=1e-15)
        self.assertGreater(np.linalg.eigvalsh(M).min(), 0)

    def test_bad_inputs(self):
        for q in ([0] * 6, [0] * 6 + [np.nan]):
            with self.assertRaises(ValueError):
                self.arm.fk(q)
        with self.assertRaises(ValueError):
            ArmKinematics(tcp_link="missing")


class PlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = ArmKinematics()
        cls.geo = SafetyGeometry(cls.arm)
        cls.points = read_waypoints()
        cls.cfg = load_config()

    def test_ik_precision_displaced_seeds(self):
        for point in self.points["rp"] + self.points["ap"]:
            q = np.array(point["q_target_rad"])
            T = self.arm.fk(q)
            sol = solve_ik(
                T,
                q + np.array([0.06, -0.03, 0.02, -0.04, 0.04, 0.02, -0.01]),
                model=self.arm,
                starts=2,
            )
            self.assertLess(sol.position_error_m, 1e-6)
            self.assertLess(sol.orientation_error_rad, 1e-6)
            self.assertGreaterEqual(sol.limit_margin_deg, 15 - 1e-7)
            self.assertGreater(sol.clearance_mm, 15)

    def test_ik_unreachable_and_bad_rotation(self):
        T = np.eye(4)
        T[:3, 3] = [3, 0, 3]
        with self.assertRaises(ValueError):
            solve_ik(T, starts=1, max_iterations=15, secondary=False)
        T[0, 0] = 2
        with self.assertRaises(ValueError):
            solve_ik(T)

    def test_reject_collision_target(self):
        T = np.eye(4)
        T[:3, 3] = [0, 0, 0.2]
        with self.assertRaises(ValueError):
            solve_ik(T, starts=2, max_iterations=40, secondary=False)

    def test_minimum_jerk_endpoints_and_limits(self):
        p = MinimumJerk.plan(np.zeros(7), np.linspace(0.1, 1, 7), [0.3] * 7, [0.4] * 7)
        for t in (-1, 0, p.duration, p.duration + 1):
            q, v, a = p.sample(t)
            np.testing.assert_array_equal(v, np.zeros(7))
            np.testing.assert_array_equal(a, np.zeros(7))
        samples = [p.sample(t) for t in np.linspace(0, p.duration, 1001)]
        self.assertLessEqual(max(max(abs(v)) for _, v, _ in samples), 0.3 + 1e-10)
        self.assertLessEqual(max(max(abs(a)) for _, _, a in samples), 0.4 + 1e-10)

    def test_formal_legs_have_one_velocity_peak_and_no_50mm_rebound(self):
        for stage in STAGES:
            start = np.array(self.points["initial_q_rad"])
            for row, _ in schedule(self.points[stage], stage, repeats=2):
                target = np.array(row["q_target_rad"])
                path = plan_approach(start, target, self.cfg)
                self.assertIsInstance(path, MinimumJerk)
                q, v, a = map(np.array, zip(*(path.sample(t) for t in np.linspace(0, path.duration, 101))))
                np.testing.assert_array_equal(q[0], start)
                np.testing.assert_array_equal(q[-1], target)
                self.assertTrue(np.all(np.diff(q, axis=0) * (target - start) >= 0))
                for speed in abs(v).T:
                    if speed.max() > 0:
                        self.assertEqual(np.argmax(speed), 50)
                        self.assertTrue(np.all(np.diff(speed[:51]) > 0))
                        self.assertTrue(np.all(np.diff(speed[50:]) < 0))
                self.assertTrue(np.all(abs(v) <= np.array(self.cfg["velocity"]) + 1e-10))
                self.assertTrue(np.all(abs(a) <= np.array(self.cfg["acceleration"]) + 1e-10))
                tip = self.arm.fk(target)[:3, 3]
                errors = [np.linalg.norm(self.arm.fk(p)[:3, 3] - tip) for p in q]
                self.assertLess(near_target_rebound_m(errors), 1e-9)
                start = target
        self.assertAlmostEqual(near_target_rebound_m([.08, .049, .025, .032, 0.]), .007)
        self.assertAlmostEqual(near_target_rebound_m([.008, .018, .0]), .010)

    def test_pinhole_pair_separation_and_camera_incidence(self):
        grid = np.array([[-.015, -.015, 1.], [.015, -.015, 1.],
                         [-.015, .015, 1.], [.015, .015, 1.]])
        def make_ratio(points):
            return marker_projection(points, np.zeros(3), np.eye(3), np.full(4, .01))
        self.assertAlmostEqual(make_ratio(grid), 3., delta=.002)
        # The last two spheres have different depths, with the same image coordinates.
        grid[-1] = grid[-2] * 1.25
        self.assertAlmostEqual(make_ratio(grid), 0.)
        grid[-1, -1] = -1
        self.assertEqual(make_ratio(grid), 0.)

        frames = np.array([np.eye(4)])
        points = np.array([[-.02, 0, -.02], [.02, 0, -.02], [-.02, 0, .02], [.02, 0, .02]])
        c = lambda pos: {"position_m": pos, "look_at_m": [0., 0., 0.], "fov_deg": [60, 50]}
        quality = self.geo.camera_observation_quality(None, np.eye(4),
                    [c([0., -2., 0.]), c([0., 2., 0.]), c([np.sqrt(3), -1., 0.])], points, frames=frames)
        np.testing.assert_allclose(quality["camera_incidence_deg"], [0., 180., 60.], atol=1e-12)
        self.assertEqual(quality["back_of_hand_z"], 0.)
        self.assertFalse(acceptable_observation(quality))

    def test_swept_path_and_invalid_path(self):
        q = self.points["rp"][0]["q_target_rad"]
        path = plan_approach(self.points["initial_q_rad"], q, self.cfg)
        self.assertGreater(validate_path(path, self.arm, self.geo), 0.023)
        bad = plan_approach(
            self.points["initial_q_rad"], self.arm.lower, self.cfg
        )
        with self.assertRaises(ValueError):
            validate_path(bad, self.arm, self.geo)

    def test_point_geometric_and_camera_constraints(self):
        offset, cameras, markers = load_optics()
        np.testing.assert_array_equal(self.geo.marker_radii, np.full(4, .0075))
        limits = self.points["selection_criteria"]
        self.assertEqual(limits["nominal_marker_diameter_mm"], 15.0)
        self.assertEqual(limits["min_camera_2d_sep_diameters"], MIN_CAMERA_SEPARATION_DIAMETERS)
        self.assertEqual(MIN_CAMERA_SEPARATION_DIAMETERS, 1.35)
        self.assertAlmostEqual(limits["min_camera_2d_center_sep_equivalent_mm"], 20.25)
        self.assertAlmostEqual(limits["min_camera_2d_edge_gap_equivalent_mm"], 5.25)
        points = sum((self.points[k] for k in ("rp", "calib", "ap")), [])
        xyz = np.array([p["target_position_m"] for p in points])
        height = xyz[:, 2] + self.geo.standing.torso_height_m
        self.assertLessEqual(height.min(), 1.06)
        self.assertTrue(1.38 <= height.max() <= 1.44)
        self.assertTrue(np.all(np.ptp(xyz, axis=0) > [.203, .286, .276]))
        visible_rays = 0
        for stage in STAGES:
            lo, hi = waypoint_joint_bounds(stage)
            for p in self.points[stage]:
                q = np.array(p["q_target_rad"])
                np.testing.assert_array_equal(np.clip(np.rad2deg(q), lo, hi), np.rad2deg(q))
                np.testing.assert_allclose(p["wrist_rpy_joint_deg"], np.rad2deg(q[4:]), atol=1e-12)
                self.assertGreaterEqual(self.arm.limit_margin_deg(q), 16.5)
                self.assertGreaterEqual(self.geo.clearance(q), 0.028)
                visible = self.geo.camera_visibility(q, offset, cameras, markers)
                np.testing.assert_array_equal(visible, np.ones((4, 4), dtype=bool))
                self.assertEqual(visible.sum(axis=1).tolist(), p["visible_markers_per_camera"])
                visible_rays += visible.sum()
                quality = self.geo.camera_observation_quality(q, offset, cameras, markers)
                normal = -self.arm.fk(q)[:3, 1]
                self.assertGreaterEqual(normal[2], 0)
                self.assertLessEqual(normal[1], -.15)
                self.assertTrue(acceptable_observation(quality))
                self.assertLessEqual(max(quality["camera_incidence_deg"]), 60.)
                self.assertGreaterEqual(min(quality["camera_2d_sep_diameters"]), 1.35)
                for metric, value in quality.items():
                    np.testing.assert_allclose(p[metric], value, atol=1e-12)
        self.assertEqual(visible_rays, 384)
        separation = min(p["min_camera_2d_sep_diameters"] for p in points)
        report = self.points["geometry"]
        self.assertAlmostEqual(report["min_camera_2d_sep_diameters"], separation)
        self.assertAlmostEqual(report["min_camera_2d_center_sep_equivalent_mm"], 15. * separation)
        self.assertAlmostEqual(report["min_camera_2d_edge_gap_equivalent_mm"], 15. * (separation - 1.))

    def test_rp_ap_orientation_diversity_matches_fk(self):
        for stage in ("rp", "ap"):
            lo, hi = waypoint_joint_bounds(stage)
            np.testing.assert_array_equal(lo[4:], [-45, -15, -25])
            np.testing.assert_array_equal(hi[4:], [15, 15, 25])
            points = self.points[stage]
            rotations = [self.arm.fk(p["q_target_rad"])[:3, :3] for p in points]
            observed = self.points["geometry"][f"{stage}_orientation"]
            angles = []
            for (i, j), pair in zip(combinations(range(3), 2), observed["pairs"], strict=True):
                a, b = rotations[i], rotations[j]
                geodesic = Rotation.from_matrix(a.T @ b).magnitude() * 180. / np.pi
                normal = np.rad2deg(np.arccos(np.clip(a[:, 1] @ b[:, 1], -1., 1.)))
                fingers = np.rad2deg(np.arccos(np.clip(a[:, 0] @ b[:, 0], -1., 1.)))
                self.assertEqual((pair["point_a"], pair["point_b"]),
                                 (points[i]["point_id"], points[j]["point_id"]))
                np.testing.assert_allclose([pair["orientation_deg"], pair["back_of_hand_deg"],
                                            pair["finger_direction_deg"]],
                                           [geodesic, normal, fingers], atol=1e-10, rtol=0.)
                self.assertGreaterEqual(geodesic, 45.)
                self.assertGreaterEqual(normal, 20.)
                self.assertGreaterEqual(fingers, 35.)
                angles.append([geodesic, normal, fingers])
            o, n, f = np.array(angles).T
            self.assertGreaterEqual(n.max(), 35.)
            elev = np.rad2deg(np.arcsin([-r[2, 1] for r in rotations]))
            self.assertGreaterEqual(np.ptp(elev), 25.)
            np.testing.assert_allclose(observed["back_of_hand_elevation_range_deg"], [elev.min(), elev.max()])
            self.assertAlmostEqual(observed["back_of_hand_elevation_span_deg"], np.ptp(elev))
            np.testing.assert_allclose([observed["min_pair_orientation_deg"], observed["min_pair_back_of_hand_deg"],
                                        observed["max_pair_back_of_hand_deg"], observed["min_pair_finger_direction_deg"]],
                                       [o.min(), n.min(), n.max(), f.min()])

    def test_waypoint_loader_rejects_a_redundant_measurement_orientation(self):
        a, b, c = self.points["rp"]
        redundant = {**self.points, "rp": [a, dict(a, point_id=b["point_id"]), c]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "waypoints.json"
            path.write_text(json.dumps(redundant))
            with self.assertRaisesRegex(ValueError, "rp: min_pair_orientation_deg"):
                read_waypoints(path)

    def test_calibration_transfer_projection_records_the_worst_camera(self):
        audit = self.points["geometry"]["calibration_transfer_projection"]
        calibration = {p["point_id"]: np.array(p["q_target_rad"]) for p in self.points["calib"]}
        expected = list(zip(calibration, list(calibration)[1:]))
        self.assertEqual([(p["from_point"], p["to_point"]) for p in audit["transfers"]], expected)
        worst = min(audit["transfers"], key=lambda p: p["min_camera_2d_sep_diameters"])
        self.assertEqual(worst, audit["worst_transfer"])
        a, b = (calibration[worst[k]] for k in ("from_point", "to_point"))
        q = a + worst["joint_path_fraction"] * (b - a)
        optics = load_optics()
        observation = self.geo.camera_observation_quality(q, *optics)
        self.assertAlmostEqual(worst["min_camera_2d_sep_diameters"], observation["min_camera_2d_sep_diameters"])
        self.assertEqual(worst["camera"], optics[1][np.argmin(observation["camera_2d_sep_diameters"])]["name"])

    def test_calibration_geometry_and_orientation_excitation(self):
        points = self.points["calib"]
        p = np.array([x["target_position_m"] for x in points])
        q = np.array([x["q_target_rad"] for x in points])
        s = np.linalg.svd(p - p.mean(0), compute_uv=False)
        self.assertLessEqual(s[0] / s[-1], 2.2)
        self.assertTrue(np.all(np.ptp(p, axis=0) > [.18, .24, .21]))
        self.assertTrue(np.all(np.rad2deg(np.ptp(q[:, 4:], axis=0)) > [40, 20, 35]))

    def test_whole_body_com_target_and_path_stability(self):
        from h2_control.standing import MAX_COM_SHIFT_M, WORKCELL_MIN_M, WORKCELL_MAX_M, StandingGeometry
        s = self.geo.standing
        heavy = StandingGeometry(self.arm, hand_mass_scale=1.2)
        tree = self.arm.tree
        torso_z = tree.poses("pelvis")[0]["torso_link"][2, 3]
        self.assertAlmostEqual(s.torso_height_m, 1.1618585374, places=9)
        points = [p for stage in ("rp", "calib", "ap") for p in self.points[stage]]
        for row in points:
            q = np.array(row["q_target_rad"])
            p = np.array(row["target_position_m"])
            self.assertTrue(np.all((p >= WORKCELL_MIN_M) & (p <= WORKCELL_MAX_M)))
            mass, center, _ = tree.aggregate("pelvis", dict(zip(self.arm.names, q)))
            self.assertAlmostEqual(s.mass_kg, mass, places=12)
            np.testing.assert_allclose(s.com(q), center - [0, 0, torso_z], atol=1e-14)
            neck = tree.poses("pelvis", dict(zip(self.arm.names, q)))[0]["r_mount_neck"]
            hand_mass, local_center, _ = tree.aggregate("r_mount_neck")
            hand_center = neck[:3, :3] @ local_center + neck[:3, 3]
            expected_loaded = (mass * center + .2 * hand_mass * hand_center) / (mass + .2 * hand_mass)
            np.testing.assert_allclose(heavy.com(q), expected_loaded - [0, 0, torso_z], atol=1e-14)
            xy, delta, shift, margin = s.metrics(q)
            np.testing.assert_allclose(xy, row["com_ground_xy_m"], atol=1e-14)
            np.testing.assert_allclose(delta * 1000, row["com_shift_xy_mm"], atol=1e-12)
            self.assertLess(shift, MAX_COM_SHIFT_M)
            self.assertGreater(margin, .06)
            self.assertLess(heavy.metrics(q)[2], MAX_COM_SHIFT_M)
            self.assertGreater(heavy.metrics(q)[3], .06)
        for stage in STAGES:
            start = self.points["initial_q_rad"]
            for row, _ in schedule(self.points[stage], stage, repeats=2):
                path = plan_approach(start, row["q_target_rad"], self.cfg)
                for t in np.linspace(0, path.duration, 31):
                    _, _, shift, margin = heavy.metrics(path.sample(t)[0])
                    self.assertLess(shift, MAX_COM_SHIFT_M)
                    self.assertGreater(margin, .06)
                start = row["q_target_rad"]
        for p in self.points["paths"].values():
            self.assertEqual((p["settle_s"], p["window_s"], p["dwell_s"]), (2., 1., 3.))
            self.assertGreaterEqual(p["minimum_path_clearance_bound_mm"], 15)
            self.assertGreaterEqual(p["minimum_path_limit_margin_bound_deg"], 15)
            self.assertLessEqual(p["max_rebound_after_tcp_within_50mm_mm"], .001)
            self.assertGreaterEqual(p["minimum_path_back_of_hand_z_bound"], 0)
            self.assertLessEqual(p["maximum_path_back_of_hand_y_bound"], -.15)

    def test_schedule_initial_and_counts(self):
        for stage, names in (("rp", "ABC"), ("ap", "DEF")):
            points = self.points[stage]
            visits = [(row["point_id"], trial) for row, trial in schedule(points, stage)]
            self.assertEqual(visits, [(names[-1], 0)] + [(p, t) for t in range(1, 21) for p in names])
            for i, (point, trial) in enumerate(visits[1:], 1):
                self.assertEqual(visits[i - 1][0], names[names.index(point) - 1])
            self.assertEqual(schedule(points, stage, 1), [(p, 1) for p in points])
            self.assertEqual(schedule(points[:1], stage, 2), [(points[0], 1), (points[0], 2)])
        self.assertEqual(len(schedule(self.points["calib"], "calib")), 18)

    def test_obb_and_ray(self):
        box = (np.zeros(3), np.eye(3), np.ones(3))
        self.assertEqual(box_gap(box, (np.array([3, 0, 0]), np.eye(3), np.ones(3))), 1)
        self.assertTrue(ray_box(np.array([3, 0, 0]), np.array([-3, 0, 0]), box))
        self.assertFalse(ray_box(np.array([3, 3, 0]), np.array([-3, 3, 0]), box))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.model = ArmKinematics()
        self.cfg = load_config()
        self.q = np.array([-0.6, -0.5, 0, 0.4, 0, 0, 0])

    def test_all_modes_five_fields(self):
        for mode in ("pd_baseline", "pd_tuned", "pd_gravity", "adaptive_precision"):
            c = PrecisionController(mode)
            cmd = c.update(self.q, np.zeros(7), self.q, np.zeros(7), 0.01)
            self.assertEqual(len(cmd.as_tuple()), 5)
            np.testing.assert_allclose(
                cmd.tau,
                self.model.gravity(self.q)
                if mode in ("pd_gravity", "adaptive_precision")
                else np.zeros(7),
            )

    def test_profiles_and_zero_integral_pd_with_gravity(self):
        with_ki = load_config(profile="with_ki")
        no_ki = load_config(profile="no_ki")
        self.assertEqual(with_ki["profile"], "with_ki")
        self.assertTrue(all(k > 0 for k in with_ki["ki"]))
        self.assertEqual(no_ki["profile"], "no_ki")
        self.assertEqual(no_ki["mode"], "pd_gravity")
        self.assertNotIn("low_speed_compensation", no_ki)
        self.assertNotIn("profiles", no_ki)
        c = PrecisionController(no_ki["mode"], no_ki, self.model)
        zero = np.zeros(7)
        for _ in range(250):
            command = c.update(self.q, zero, self.q + .001, zero, .01)
        np.testing.assert_array_equal(c.ki, zero)
        np.testing.assert_array_equal(c.disturbance, zero)
        np.testing.assert_array_equal(c.low_speed_ff, zero)
        np.testing.assert_allclose(command.tau, self.model.gravity(self.q))
        with self.assertRaisesRegex(ValueError, "无效控制档位"):
            load_config(profile="invalid")

    def test_velocity_feedforward(self):
        c = PrecisionController("pd_tuned")
        v = np.ones(7) * 0.01
        np.testing.assert_array_equal(c.update(self.q, v, self.q, v, 0.01).dq, v)

    def test_noise_deadband(self):
        c = PrecisionController()
        for i in range(50):
            c.update(self.q, np.zeros(7), self.q + 1e-7, np.zeros(7), 0.01)
        np.testing.assert_array_equal(c.disturbance, np.zeros(7))

    def test_anti_windup_and_complete_torque_limit(self):
        c = PrecisionController()
        for i in range(400):
            cmd = c.update(self.q, np.zeros(7), self.q + 2, np.zeros(7), 0.01)
            tau = cmd.kp * (cmd.q - self.q) + cmd.tau
            self.assertTrue(
                np.all(abs(tau) <= TAU_MAX * self.cfg["torque_fraction"] + 1e-9)
            )
            self.assertTrue(np.all(abs(c.disturbance) <= self.cfg["integral_limit"]))
        self.assertTrue(c.saturated.any())
        self.assertLess(np.linalg.norm(c.disturbance), 1e-8)

    def test_motion_gating_and_reset(self):
        c = PrecisionController()
        c.disturbance[:] = 0.1
        c.update(self.q, np.zeros(7), self.q + 1e-3, np.ones(7), 0.01)
        self.assertTrue(np.all(c.disturbance < 0.1))
        c.reset()
        np.testing.assert_array_equal(c.disturbance, np.zeros(7))

    def test_invalid_gain_scales(self):
        for name in ('position_scale', 'damping_scale', 'integral_scale'):
            for value in (-.1, 1.1, np.nan, True, "0.5", [1., 1.]):
                with self.assertRaises(ValueError):
                    PrecisionController(**{name: value})

    def test_independent_real_position_and_damping_preserve_integral_gain(self):
        c = PrecisionController(config=self.cfg, gain_scale=.5,
                                position_scale=.75, damping_scale=1.)
        np.testing.assert_allclose(c.kp, np.array(self.cfg['kp']) * .75)
        np.testing.assert_allclose(c.kd, self.cfg['kd'])
        np.testing.assert_allclose(c.ki, np.array(self.cfg['ki']) * .5)
        command = c.update(self.q, np.zeros(7), self.q + .001, np.full(7, .005), .01)
        self.assertTrue(np.all(c.disturbance > 0.))
        self.assertTrue(np.all(abs(command.tau + command.kp * (command.q - self.q)
                                  + command.kd * command.dq) <= c.budget))

    def test_independent_axis_integral_scale_stays_within_configured_gain(self):
        scales = np.array([1., 1.75, 1., 1., 1., 1., 1.])
        c = PrecisionController(config=self.cfg, gain_scale=.5, integral_scale=scales)
        np.testing.assert_allclose(c.ki, np.array(self.cfg['ki']) * .5 * scales)
        for scales in ([1., 3., 1., 1., 1., 1., 1.], [1., np.nan, 1., 1., 1., 1., 1.], [1., 1.]):
            with self.assertRaises(ValueError):
                PrecisionController(config=self.cfg, gain_scale=.5, integral_scale=scales)

    def test_zero_position_gain_backs_off_velocity_to_fit_torque_budget(self):
        cfg = {**self.cfg, "kp": [*self.cfg["kp"][:6], 0.], "torque_fraction": .1}
        controller = PrecisionController("pd_tuned", cfg)
        velocity = np.zeros(7)
        velocity[-1] = -2 * controller.budget[-1] / controller.kd[-1]
        command = controller.update(self.q, velocity, self.q, np.zeros(7), .01)
        np.testing.assert_array_equal(command.q, self.q)
        self.assertAlmostEqual(command.kd[-1] * (command.dq[-1] - velocity[-1]), controller.budget[-1])

    def test_bad_configuration(self):
        for change in (
            {"kp": [1e5] * 7},
            {"kp": [*self.cfg["kp_max"][:6], self.cfg["kp_max"][-1] + .01]},
            {"kd": [self.cfg["kd_max"][0] + .01, *self.cfg["kd_max"][1:]]},
            {"torque_fraction": 1.0},
            {"kd": [-1] * 7},
            {"ki": [np.nan] * 7},
            {"ki": [1.] * 6},
            {"ki": [True] * 7},
            {"adapt_velocity_rad_s": 0},
            {"integral_leak_per_s": float("nan")},
            {"low_speed_compensation": {**self.cfg["low_speed_compensation"], "limit_nm": TAU_MAX}},
            {"low_speed_compensation": {**self.cfg["low_speed_compensation"], "transition_rad": 0.}},
        ):
            cfg = dict(self.cfg)
            cfg.update(change)
            with self.assertRaises(ValueError):
                PrecisionController(config=cfg)
        with self.assertRaises(ValueError):
            PrecisionController("other")

    def test_low_speed_compensation_is_bounded_and_resettable(self):
        controller = PrecisionController()
        zeros = np.zeros(7)
        controller.update(self.q, zeros, self.q + 1e-7, zeros, .01)
        np.testing.assert_array_equal(controller.low_speed_ff, zeros)
        for _ in range(80):
            controller.update(self.q, zeros, self.q + .001, zeros, .01)
        limit = self.cfg["low_speed_compensation"]["limit_nm"]
        np.testing.assert_allclose(controller.low_speed_ff, limit, atol=1e-6)
        for _ in range(100):
            controller.update(self.q, zeros, self.q + .001, np.full(7, .4), .01)
        np.testing.assert_allclose(controller.low_speed_ff, zeros, atol=1e-6)
        controller.reset()
        np.testing.assert_array_equal(controller.filtered_velocity_error, zeros)

    def test_finite_command_inputs(self):
        c = PrecisionController()
        for dt in (0, 0.1, np.nan):
            with self.assertRaises(ValueError):
                c.update(self.q, np.zeros(7), self.q, np.zeros(7), dt)


class HardwareSafetyTests(unittest.TestCase):
    def setUp(self):
        self.model = ArmKinematics()
        self.cfg = load_config()
        self.q = np.array([-0.6, -0.5, 0, 0.4, 0, 0, 0])

    def command(self):
        return PrecisionController().update(
            self.q, np.zeros(7), self.q, np.zeros(7), 0.01
        )

    def test_guard_soft_limit_step_gain_and_nan(self):
        for field, value in [
            ("q", self.model.upper),
            ("kp", np.ones(7) * 1e4),
            ("dq", np.ones(7) * 1e3),
            ("tau", TAU_MAX * 2),
            ("q", np.ones(7) * np.nan),
        ]:
            c = self.command()
            setattr(c, field, value)
            with self.assertRaises((RuntimeError, ValueError)):
                CommandGuard(self.model, self.cfg).check(c, self.q)
        g = CommandGuard(self.model, self.cfg)
        g.check(self.command(), self.q)
        c = self.command()
        c.q += 0.03
        with self.assertRaises(RuntimeError):
            g.check(c, self.q)

    def test_guard_tracking_error(self):
        CommandGuard(self.model, self.cfg).check(self.command(), self.q + .079)
        with self.assertRaisesRegex(RuntimeError, "Tracking error"):
            CommandGuard(self.model, self.cfg).check(self.command(), self.q + .081)
        for key, message in (("kp", "Gain limit"), ("kd", "Gain limit")):
            command = self.command()
            setattr(command, key, np.asarray(self.cfg[f"{key}_max"]) + .001)
            with self.assertRaisesRegex(RuntimeError, message):
                CommandGuard(self.model, self.cfg).check(command, self.q)

    def test_release_duration_and_tracking_limit_require_finite_values(self):
        cfg = dict(self.cfg)
        cfg.pop("quick_release_s")
        self.assertEqual(RealBackend("fake", self.model, cfg).quick_release_s, 1.)
        for key in ("quick_release_s", "max_tracking_error_rad"):
            for invalid in (True, "0.1", np.nan, np.inf, 0., -.1, 3.):
                with self.subTest(key=key, invalid=invalid), self.assertRaisesRegex(ValueError, key):
                    RealBackend("fake", self.model, {**cfg, key: invalid})

    def test_guard_checks_complete_torque_with_measured_velocity(self):
        command = self.command()
        command.tau[-1] = TAU_MAX[-1] * self.cfg["torque_fraction"]
        velocity = np.zeros(7)
        velocity[-1] = -.2
        with self.assertRaisesRegex(RuntimeError, "Estimated total torque limit"):
            CommandGuard(self.model, self.cfg).check(command, self.q, velocity)

    def test_fsm_rejected(self):
        b = RealBackend("test", self.model, self.cfg)
        b.client = Mock()
        b.client.GetFsmId.return_value = (0, 3)
        with self.assertRaises(RuntimeError):
            b.check_fsm()

    def test_replayed_tick_does_not_refresh_watchdog(self):
        from types import SimpleNamespace

        b = RealBackend("test", self.model, self.cfg)
        m = SimpleNamespace(tick=1)
        b._state(m)
        when = b.state_time
        b._state(m)
        self.assertEqual(b.state_time, when)
        b._state(SimpleNamespace(tick=2))
        self.assertEqual(b.last_tick, 2)

    def test_measured_over_torque_and_held_nan(self):
        from types import SimpleNamespace

        b = RealBackend("test", self.model, self.cfg)
        motors = [SimpleNamespace(q=0.0, dq=0.0, tau_est=0.0) for _ in range(35)]
        b.state = SimpleNamespace(motor_state=motors)
        b.state_time = time.monotonic()
        motors[28].tau_est = 11
        with self.assertRaises(RuntimeError):
            b.observe()
        motors[28].tau_est = 0
        b.hold = {15: 0.0}
        motors[15].q = float("nan")
        with self.assertRaises(RuntimeError):
            b.observe()

    def test_stale_feedback(self):
        b = RealBackend("test", self.model, self.cfg)
        with self.assertRaises(TimeoutError):
            b.observe()

    def test_disable_even_when_fade_fails(self):
        b = RealBackend("test", self.model, self.cfg)
        b.client = Mock()
        b.client.DisableArmSDK.return_value = 0
        b.enabled = True
        b.weight = 1.
        b.last_command = self.command()
        b._ramp = Mock(side_effect=OSError("DDS lost"))
        with self.assertRaises(OSError):
            b.close()
        b.client.DisableArmSDK.assert_called_once()
        self.assertFalse(b.enabled)

    def test_disable_failure_propagated(self):
        b = RealBackend("test", self.model, self.cfg)
        b.client = Mock()
        b.client.DisableArmSDK.return_value = 7
        b.enabled = True
        with self.assertRaises(RuntimeError):
            b.close()

    def test_packet_indices_crc_and_held_pose(self):
        from types import SimpleNamespace

        b = RealBackend("test", self.model, self.cfg)
        b.hold = {i: float(i) / 100 for i in [*range(15, 22), 29, 30]}
        b.cmd = SimpleNamespace(motor_cmd=[SimpleNamespace() for _ in range(35)])
        b.crc = Mock()
        b.crc.Crc.return_value = 123
        b.publisher = Mock()
        command = self.command()
        b._publish(command, 0.4)
        self.assertEqual(b.cmd.motor_cmd[31].q, 0.4)
        self.assertEqual(b.cmd.crc, 123)
        for j, i in enumerate(range(22, 29)):
            self.assertEqual(b.cmd.motor_cmd[i].q, command.q[j])
        for i, q in b.hold.items():
            self.assertEqual(b.cmd.motor_cmd[i].q, q)

    def test_ramp_smooth_endpoints(self):
        b = RealBackend("test", self.model, self.cfg)
        b._publish = Mock()
        b.active = True
        b.feedback = Mock(return_value=ArmFeedback(self.q, np.zeros(7), np.zeros(7)))
        with patch("h2_control.real.time.sleep"):
            b._ramp(self.command(), 0, 1)
        weights = [v.args[1] for v in b._publish.call_args_list]
        self.assertEqual(weights[0], 0)
        self.assertEqual(weights[-1], 1)
        self.assertTrue(np.all(np.diff(weights) >= 0))


if __name__ == "__main__":
    unittest.main()
