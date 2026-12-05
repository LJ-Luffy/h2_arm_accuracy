"""MuJoCo-only closed-loop and full three-stage regression gates."""

import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None


@unittest.skipUnless(HAS_MUJOCO, "MuJoCo optional; run .venv/bin/python")
class ControlPhysicsTests(unittest.TestCase):
    def test_fast_mass_and_gravity_against_mujoco(self):
        import mujoco
        from h2_sim.runtime import ArmSimulation
        from h2_control.model import ArmKinematics

        s = ArmSimulation()
        a = ArmKinematics()
        for q in np.random.default_rng(9).uniform(
            a.lower + 0.3, a.upper - 0.3, (10, 7)
        ):
            s.reset(q)
            M = np.zeros((7, 7))
            mujoco.mj_fullM(s.model, s.data, M)
            np.testing.assert_allclose(a.mass_matrix(q), M, atol=2e-14)
            np.testing.assert_allclose(a.gravity(q), s.data.qfrc_bias, atol=2e-14)

    def test_noise_quantization_and_mass_mismatch_active(self):
        from h2_sim.runtime import ArmSimulation

        s = ArmSimulation(profile="perturbed")
        q, _ = s.observe()
        quantum = s.config["encoder_quantization_rad"]
        np.testing.assert_allclose(q / quantum, np.round(q / quantum))
        nominal = ArmSimulation()
        body = s.model.body("r_wrist").id
        self.assertAlmostEqual(
            s.model.body_mass[body] / nominal.model.body_mass[body], 1.2
        )
        self.assertEqual(s.delay_ticks, 3)
        self.assertTrue(np.all(s.static > s.dynamic))
        self.assertGreater(np.linalg.norm(s.external_amplitude), 0)

    def test_offline_comparison_counts_and_blocked_tcp_guard(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from tools.benchmark_control import comparison_schedule, high_friction_profile, stall
        from h2_control.controller import load_config
        from h2_control.experiment import STAGES, read_waypoints
        from h2_control.model import ArmKinematics
        from h2_sim.runtime import ArmSimulation

        points = read_waypoints()
        for stage, count in zip(STAGES, (42, 48, 48)):
            with self.subTest(stage=stage):
                visits = comparison_schedule(points[stage], stage)
                self.assertEqual(sum(trial > 0 for _, trial in visits), count)
                self.assertTrue(all(a != b for (a, _), (b, _) in zip(visits, visits[1:])))
        simulation = ArmSimulation(profile="perturbed", config=high_friction_profile())
        self.assertEqual(simulation.noise_ticks, 10)
        simulation.step()
        np.testing.assert_allclose(simulation.data.qfrc_applied[simulation.dofs],
                                   simulation.external_bias + simulation.external_amplitude * np.sin(np.arange(7)))
        d, e, _ = [np.array(p["q_target_rad"]) for p in points["ap"]]
        report = stall(load_config(), ArmKinematics(), d, e)
        self.assertIn("0.08 rad", report["guard"])
        self.assertLess(report["max_joint_travel_after_contact_rad"], .002)
        self.assertGreater(report["impulse_before_trigger_ns"], 0.)

    def test_adaptation_beats_gravity_with_unknown_payload(self):
        from h2_control.experiment import SimulationBackend
        from h2_control.controller import PrecisionController
        from h2_control.model import ArmKinematics

        q = np.array([-0.6, -0.5, 0, 0.4, 0, 0, 0])
        a = ArmKinematics()
        results = {}
        for mode in ("pd_gravity", "adaptive_precision"):
            s = SimulationBackend()
            s.reset(q)
            c = PrecisionController(mode)
            errors = []
            for tick in range(4500):
                cmd = (
                    c.update(*s.observe(), q, np.zeros(7), 0.01)
                    if tick % 10 == 0
                    else None
                )
                s.step(cmd)
                if tick > 3500 and tick % 10 == 0:
                    errors.append(
                        np.linalg.norm(a.fk(s.truth)[:3, 3] - a.fk(q)[:3, 3]) * 1000
                    )
            results[mode] = np.mean(errors)
        self.assertLess(results["adaptive_precision"], 0.2)
        self.assertLess(results["adaptive_precision"], results["pd_gravity"])

    def test_demo_reports_six_arrivals_and_does_not_write_logs(self):
        with tempfile.TemporaryDirectory(prefix="h2_control_demo_") as temp:
            output = Path(temp) / "logs"
            run = subprocess.run(
                [sys.executable, str(ROOT / "scripts/run_experiment.py"), "--mode", "sim",
                 "--stage", "demo", "--out", str(output)],
                cwd=ROOT, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            visits = re.findall(r"^\[(RP|AP) [1-3]/3\] 点 ([A-F]).*?误差: ([\d.]+) mm",
                                run.stdout, flags=re.MULTILINE)
            self.assertEqual([point for _, point, _ in visits], list("ABCDEF"))
            self.assertTrue(all(float(error) < 1 for _, _, error in visits))
            self.assertIn("合计 6 次", run.stdout)
            self.assertFalse(output.exists())

    def test_reports_when_sample_rate_misses_entire_window(self):
        from h2_control.controller import load_config
        from h2_control.experiment import run_simulation

        cfg = {**load_config(), "settle_s": .503, "window_s": .001}
        with self.assertRaisesRegex(ValueError, "稳态窗无采样帧"):
            run_simulation(controller_config=cfg, stages=("rp",), point_ids=["A"], repeats=1, progress=False)

    def test_reference_precision_three_stage_pipeline(self):
        from h2_control.controller import load_config
        from h2_control.experiment import run_simulation, evaluate_pipeline
        from h2_control.standing import MAX_COM_SHIFT_M, MIN_SUPPORT_MARGIN_M

        with tempfile.TemporaryDirectory(prefix="h2_control_pipeline_") as temp:
            # Preserve the original precision gates on the fixed comparison baseline.
            config = load_config(ROOT / "tests/fixtures/arm_controller_legacy.yaml")
            run_simulation(temp, controller_config=config, progress=False)
            summary = evaluate_pipeline(temp)
            self.assertEqual(summary["visits"], 138)
            self.assertLess(summary["rp_max_mm"], 0.05)
            self.assertLess(summary["ap_rp_max_mm"], 0.05)
            self.assertLess(summary["ap_max_mm"], 0.05)
            self.assertLess(summary["ad_max_mm"], 0.05)
            self.assertLess(summary["calib_rmse_mm"], 0.02)
            self.assertLess(summary["loocv_rmse_mm"], 0.02)
            self.assertLess(summary["peak_torque_percent"], 40)
            self.assertEqual((summary["settle_s"], summary["window_s"], summary["dwell_s"]), (2., 1., 3.))
            self.assertEqual(summary["settled_02mm_by_window"], 138)
            self.assertEqual(summary["settled_005mm_by_window"], 138)
            self.assertLess(summary["worst_arrival_error_mm"], .8)
            self.assertLess(summary["worst_steady_error_mm"], .05)
            self.assertLess(summary["terminal_tangent_overshoot_mm"], .25)
            self.assertLess(summary["simulated_rebound_after_tcp_within_50mm_mm"], .15)
            self.assertLess(summary["max_simulated_com_shift_mm"], MAX_COM_SHIFT_M * 1000)
            self.assertGreaterEqual(summary["min_simulated_support_margin_mm"], MIN_SUPPORT_MARGIN_M * 1000)
            self.assertLess(summary["steady_peak_to_peak_mm"], 0.05)


if __name__ == "__main__":
    unittest.main()
