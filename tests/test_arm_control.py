"""System-Python control math and transport safety regression tests."""

from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2_accuracy.kinematics import ArmModel, read_offset
from h2_control.model import ArmKinematics, MODEL, TAU_MAX
from h2_control.geometry import SafetyGeometry, box_gap, ray_box
from h2_control.ik import solve_ik
from h2_control.trajectory import MinimumJerk, plan_approach
from h2_control.controller import PrecisionController, load_config
from h2_control.experiment import read_waypoints, schedule, validate_path
from h2_control.real import CommandGuard, RealBackend


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = ArmKinematics()
        cls.reference = ArmModel(MODEL)

    def test_fk_all_tcp_choices(self):
        for link in ("right_wrist_yaw_link", "wuji_right_palm", "r_mount"):
            model = ArmKinematics(tcp_link=link)
            for q in np.random.default_rng(4).uniform(
                model.lower + 0.3, model.upper - 0.3, (4, 7)
            ):
                np.testing.assert_allclose(
                    model.fk(q), self.reference.fk(q, link), atol=2e-15
                )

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

    def test_consistent_approach_same_final_segment(self):
        q = np.array(self.points["rp"][1]["q_target_rad"])
        starts = [self.points["initial_q_rad"], self.points["rp"][0]["q_target_rad"]]
        paths = [plan_approach(s, q, self.cfg, self.arm) for s in starts]
        for attr in ("start", "end"):
            np.testing.assert_array_equal(
                getattr(paths[0].segments[-1], attr),
                getattr(paths[1].segments[-1], attr),
            )
        self.assertEqual(paths[0].segments[-1].duration, paths[1].segments[-1].duration)

    def test_approach_limit_rejection(self):
        with self.assertRaises(ValueError):
            plan_approach(
                np.zeros(7), self.arm.lower + np.deg2rad(15), self.cfg, self.arm
            )

    def test_swept_path_and_invalid_path(self):
        q = self.points["rp"][0]["q_target_rad"]
        path = plan_approach(self.points["initial_q_rad"], q, self.cfg, self.arm)
        self.assertGreater(validate_path(path, self.arm, self.geo), 0.023)
        bad = plan_approach(
            self.points["initial_q_rad"], self.arm.lower, self.cfg, consistent=False
        )
        with self.assertRaises(ValueError):
            validate_path(bad, self.arm, self.geo)

    def test_point_geometric_and_camera_constraints(self):
        import yaml

        optical = yaml.safe_load((ROOT / "config/cameras_sim.yaml").read_text())
        _, T = read_offset(ROOT / "config/tcp_marker_offset_wuji2.yaml")
        for p in sum((self.points[k] for k in ("rp", "calib", "ap")), []):
            q = np.array(p["q_target_rad"])
            self.assertGreaterEqual(self.arm.quality(q)["limit_margin_deg"], 15)
            self.assertGreater(self.geo.clearance(q), 0.025)
            visible = self.geo.camera_visibility(
                q, T, optical["cameras"], optical["markers_m"]
            )
            self.assertGreaterEqual(visible.sum(axis=0).min(), 2)
            self.assertGreaterEqual(visible.sum(axis=1).min(), 3)

    def test_calibration_geometry_and_orientation_excitation(self):
        points = self.points["calib"]
        p = np.array([x["target_position_m"] for x in points])
        q = np.array([x["q_target_rad"] for x in points])
        s = np.linalg.svd(p - p.mean(0), compute_uv=False)
        self.assertLess(s[0] / s[-1], 3.5)
        self.assertTrue(np.all(np.ptp(p, axis=0) > 0.24))
        self.assertTrue(np.all(np.rad2deg(np.ptp(q[:, 4:], axis=0)) > [60, 25, 60]))

    def test_schedule_initial_and_counts(self):
        s = schedule(self.points["rp"], "rp")
        self.assertEqual(len(s), 61)
        self.assertEqual(s[0][1], 0)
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

    def test_bad_configuration(self):
        for change in (
            {"kp": [1e5] * 7},
            {"torque_fraction": 1.0},
            {"kd": [-1] * 7},
            {"adapt_velocity_rad_s": 0},
            {"integral_leak_per_s": float("nan")},
        ):
            cfg = dict(self.cfg)
            cfg.update(change)
            with self.assertRaises(ValueError):
                PrecisionController(config=cfg)
        with self.assertRaises(ValueError):
            PrecisionController("other")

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
        with self.assertRaises(RuntimeError):
            CommandGuard(self.model, self.cfg).check(self.command(), self.q + 0.2)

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
        b.observe = Mock()
        with patch("h2_control.real.time.sleep"):
            b._ramp(self.command(), 0, 1)
        weights = [v.args[1] for v in b._publish.call_args_list]
        self.assertEqual(weights[0], 0)
        self.assertEqual(weights[-1], 1)
        self.assertTrue(np.all(np.diff(weights) >= 0))


if __name__ == "__main__":
    unittest.main()
