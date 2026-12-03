"""MuJoCo-only closed-loop and full three-stage regression gates."""

import importlib.util
from pathlib import Path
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

    def test_complete_three_stage_pipeline_20_visits(self):
        from h2_control.experiment import run_simulation, evaluate_pipeline

        with tempfile.TemporaryDirectory(prefix="h2_control_pipeline_") as temp:
            run_simulation(temp, progress=False)
            summary = evaluate_pipeline(temp)
            self.assertEqual(summary["visits"], 138)
            self.assertLess(summary["rp_max_mm"], 0.05)
            self.assertLess(summary["ap_rp_max_mm"], 0.05)
            self.assertLess(summary["ap_max_mm"], 0.05)
            self.assertLess(summary["ad_max_mm"], 0.05)
            self.assertLess(summary["calib_rmse_mm"], 0.02)
            self.assertLess(summary["loocv_rmse_mm"], 0.02)
            self.assertLess(summary["peak_torque_percent"], 40)
            self.assertEqual(summary["settled_before_2_5s"], 138)
            self.assertEqual(summary["settled_005mm_before_2_5s"], 138)
            self.assertLess(summary["terminal_tangent_overshoot_mm"], .05)
            self.assertLess(summary["max_simulated_com_shift_mm"], 15)
            self.assertLess(summary["steady_peak_to_peak_mm"], 0.05)


if __name__ == "__main__":
    unittest.main()
