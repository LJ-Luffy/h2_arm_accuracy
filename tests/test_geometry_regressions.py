"""Independent geometry and malformed-input regressions (metres, xyzw)."""
import math
from pathlib import Path
import sys
import tempfile
import unittest
import warnings
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from h2_accuracy.accuracy import evaluate_accuracy
from h2_accuracy.calibration import calibrate, fit_transform, validate_transform
from h2_accuracy.io_utils import Visit
from h2_accuracy.kinematics import (ArmModel, DEFAULT_URDF, fit_four_markers,
                                    parse_pose, resolve_offset)
from h2_accuracy.repeatability import rp_statistics


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation.as_matrix()
    result[:3, 3] = translation
    return result


def markers(rb, cad):
    return {f'M{i}': {'rb_m': r, 'cad_m': c} for i, (r, c) in enumerate(zip(rb, cad))}


class GeometryRegressions(unittest.TestCase):
    def test_fk_with_independent_rodrigues_and_fixed_axis_formula(self):
        model = ArmModel()
        q = np.array([.37, -.92, 1.03, .61, -.81, .39, -.77])
        expected = np.eye(4)
        index = 0
        for joint in model.joints:
            roll, pitch, yaw = joint['rpy']
            cr, sr = math.cos(roll), math.sin(roll)
            cp, sp = math.cos(pitch), math.sin(pitch)
            cy, sy = math.cos(yaw), math.sin(yaw)
            rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            origin = np.eye(4)
            origin[:3, :3], origin[:3, 3] = rz @ ry @ rx, joint['xyz']
            expected = expected @ origin
            if joint['type'] != 'fixed':
                x, y, z = joint['axis']
                cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                local = np.eye(3) + math.sin(q[index]) * cross + (1 - math.cos(q[index])) * cross @ cross
                expected[:3, :3] = expected[:3, :3] @ local
                index += 1
            np.testing.assert_allclose(model.fk(q, joint['child']), expected, atol=1e-14)

    def test_invalid_model_yaml_and_urdf_are_actionable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.yaml'
            for invalid in [None, [], {}, {'joints': []}, {'joints': [{}]}]:
                path.write_text(yaml.safe_dump(invalid))
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    ArmModel(path)
            for mutation in ['missing_parent', 'duplicate_child', 'missing_limit']:
                tree = ET.parse(DEFAULT_URDF)
                joint = tree.find("./joint[@name='right_wrist_yaw_joint']")
                if mutation == 'missing_parent':
                    joint.remove(joint.find('parent'))
                elif mutation == 'duplicate_child':
                    joint.find('child').set('link', 'right_wrist_pitch_link')
                else:
                    joint.remove(joint.find('limit'))
                urdf = Path(tmp) / 'model.urdf'
                tree.write(urdf)
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    ArmModel(urdf)
        with self.assertRaisesRegex(ValueError, 'mapping'):
            resolve_offset(None)

    def test_marker_fit_rotation_inverse_and_geometry_diagnostics(self):
        rb = np.array([[0, 0, 0], [.062, .001, .004], [.013, .043, -.002], [-.011, .017, .031]])
        known = transform(Rotation.from_euler('xyz', [.7, -.4, 1.2]), [.023, -.017, .006])
        cad = rb @ known[:3, :3].T + known[:3, 3]
        fitted, report = fit_four_markers(markers(rb, cad))
        np.testing.assert_allclose(fitted, known, atol=1e-15)
        np.testing.assert_allclose(np.asarray(report['T_rb_cad']) @ fitted, np.eye(4), atol=1e-15)
        self.assertEqual(report['warnings'], [])
        self.assertAlmostEqual(np.linalg.det(fitted[:3, :3]), 1)
        for label, changed in [('units', cad * 1000), ('labels', cad[[1, 0, 2, 3]]),
                               ('mirror', cad * [-1, 1, 1])]:
            with self.subTest(label=label), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                bad, diagnostics = fit_four_markers(markers(rb, changed))
                self.assertTrue(caught)
                self.assertTrue(diagnostics['warnings'])
                self.assertGreater(diagnostics['max_m'], .001)
                self.assertAlmostEqual(np.linalg.det(bad[:3, :3]), 1)
        square = np.array([[0., 0, 0], [.1, 0, 0], [0, .1, 0], [.1, .1, 0]])
        with warnings.catch_warnings(record=True):
            _, diagnostics = fit_four_markers(markers(square, square))
        self.assertTrue(diagnostics['near_symmetric'])
        self.assertIn('coplanar', ' '.join(diagnostics['warnings']))
        near_line = np.array([[0., 0, 0], [.1, 0, 0], [.2, 1e-10, 0], [.3, 0, 1e-10]])
        with self.assertRaisesRegex(ValueError, 'collinear'):
            fit_four_markers(markers(near_line, near_line))
        with self.assertRaisesRegex(ValueError, 'cad_m and rb_m'):
            fit_four_markers(dict.fromkeys('ABCD', {}))

    def test_se3_refinement_translation_coupling_and_large_rotation(self):
        rng = np.random.default_rng(193)
        points = rng.normal(0, .1, (18, 3)) + [2, -.7, 4]
        local = Rotation.random(18, random_state=rng)
        external = Rotation.from_rotvec(np.array([.3, -.4, .5]) / math.sqrt(.5) * (math.pi - 1e-5))
        translation = np.array([-.93, 1.24, .74])
        target = external.apply(points) + translation
        measured_rot = (external * local).as_matrix()
        for weight in [0., .05, 1.]:
            fit = fit_transform(points, target, local.as_matrix(), measured_rot, weight)
            np.testing.assert_allclose(fit[:3, :3], external.as_matrix(), atol=1e-12)
            np.testing.assert_allclose(fit[:3, 3], translation, atol=1e-12)
        noisy = target + rng.normal(0, .002, target.shape)
        fit = fit_transform(points, noisy, local.as_matrix(), measured_rot, .05)
        # The translation optimum must move with the fitted rotation even when
        # the source cloud is far from its coordinate origin.
        np.testing.assert_allclose(fit[:3, :3] @ points.mean(0) + fit[:3, 3], noisy.mean(0), atol=1e-14)

    def test_invalid_rotations_and_scaled_transforms_are_rejected(self):
        points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        rotations = np.tile(np.eye(3), (4, 1, 1))
        for kind in ['reflection', 'scale', 'nan', 'wrong_shape']:
            bad = rotations.copy()
            if kind == 'reflection':
                bad[0, 0, 0] = -1
            elif kind == 'scale':
                bad[0, 0, 0] = 1 + 1e-6
            elif kind == 'nan':
                bad[0, 0, 0] = np.nan
            else:
                bad = bad[0]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                fit_transform(points, points, rotations, bad, .05)
        scaled = np.eye(4)
        scaled[0, 0] += 1e-6
        with self.assertRaisesRegex(ValueError, 'rigid transform'):
            validate_transform(scaled, 'scaled')
        for q in [[0, 0, 0, 0], [0, 0, 0, 2], [0, np.nan, 0, 1], [0, 0, 1]]:
            with self.subTest(q=q), self.assertRaises(ValueError):
                parse_pose({'xyz_m': [0, 0, 0], 'quat_xyzw': q})

    def test_loocv_excludes_position_and_orientation_of_held_sample(self):
        model = ArmModel()
        rng = np.random.default_rng(246)
        external = transform(Rotation.from_euler('xyz', [.4, -.7, .2]), [.7, -.2, 1.3])
        offset = transform(Rotation.from_euler('xyz', [-.2, .3, .5]), [.09, .01, -.02])
        visits = []
        for i in range(15):
            q = rng.uniform(-.5, .5, 7)
            actual = external @ model.predict_rb(q, offset)
            position = actual[:3, 3].copy()
            orientation = Rotation.from_matrix(actual[:3, :3])
            if i == 0:
                position += [.01, -.02, .03]
                orientation = orientation * Rotation.from_euler('z', .15)
            visits.append(Visit('calib', str(i), 1, position, orientation.as_quat(), q, 100))
        fitted = calibrate(visits, model, model.tip_link, offset, .05)
        held = fitted['residuals'][0]
        np.testing.assert_allclose([held['loocv_d' + a + '_mm'] for a in 'xyz'], [10, -20, 30], atol=1e-10)
        self.assertAlmostEqual(held['loocv_angle_deg'], math.degrees(.15), places=10)
        self.assertIn('measured_world - predicted_world', fitted['residual_convention'])
        self.assertFalse(np.allclose(fitted['T_world_torso'], external, atol=1e-5))
        visits[0].trial = 2
        with self.assertRaisesRegex(ValueError, 'trial=1'):
            calibrate(visits, model, model.tip_link, offset, .05)

    def test_calibration_averages_per_frame_fk_before_fitting(self):
        model = ArmModel()
        rng = np.random.default_rng(701)
        external = transform(Rotation.from_euler('xyz', [.4, -.7, .2]), [.7, -.2, 1.3])
        offset = transform(Rotation.from_euler('xyz', [-.2, .3, .5]), [.09, .01, -.02])
        visits = []
        for i in range(15):
            q = rng.uniform(-.7, .7, 7)
            frames_q = np.tile(q, (2, 1))
            frames_q[:, 0] += np.deg2rad([-2., 2.])
            actual = np.stack([external @ model.predict_rb(angles, offset) for angles in frames_q])
            visit = Visit('calib', str(i), 1, actual[:, :3, 3].mean(0),
                          Rotation.from_matrix(actual[:, :3, :3]).mean().as_quat(), q, 2)
            visit.joint_samples = frames_q
            visits.append(visit)
        fitted = calibrate(visits, model, model.tip_link, offset, .05)
        np.testing.assert_allclose(fitted['T_world_torso'], external, atol=1e-12)
        self.assertLess(fitted['loocv_max_error_mm'], 1e-9)
        for visit in visits:
            visit.joint_samples = None
        legacy = calibrate(visits, model, model.tip_link, offset, .05)
        self.assertGreater(legacy['rmse_mm'], .01)

    def _ap_data(self, with_orientation=True, with_offset=True):
        external = transform(Rotation.from_euler('xyz', [.3, -.4, .6]), [1.1, -.2, .8])
        offset = transform(Rotation.from_euler('xyz', [-.7, .2, -.3]), [.06, .02, -.01] if with_offset else [0, 0, 0])
        goal_rot = Rotation.from_euler('xyz', [-.2, .5, .7])
        goals = [[.2, -.3, .1], [.3, -.4, .2], [.4, -.2, .3]]
        visits, waypoints = [], []
        for name, goal in zip('DEF', goals):
            waypoints.append({'point_id': name, 'target_position_m': goal,
                              'target_quaternion_xyzw': -goal_rot.as_quat()})
            torso_tcp = transform(goal_rot, np.asarray(goal) + [.001, -.002, .003])
            world_rb = external @ torso_tcp @ offset
            for trial in range(1, 21):
                q = Rotation.from_matrix(world_rb[:3, :3]).as_quat() if with_orientation else None
                visits.append(Visit('ap', name, trial, world_rb[:3, 3], q, None, 100))
        return visits, waypoints, np.linalg.inv(external), offset

    def test_ap_full_transform_lever_arm_and_signed_errors(self):
        data = self._ap_data()
        summary, rows, distances = evaluate_accuracy(*data)
        for row in summary:
            np.testing.assert_allclose([row['dx_mm'], row['dy_mm'], row['dz_mm']], [1, -2, 3], atol=1e-12)
            self.assertAlmostEqual(row['ap_mm'], math.sqrt(14), places=10)
            self.assertLess(row['center_angle_error_deg'], 1e-10)
            self.assertLess(row['rp_mm'], 1e-10)
        for row in distances:
            self.assertAlmostEqual(row['ad_mm'], 0, places=10)
        self.assertEqual(len(rows), 60)
        with self.assertRaisesRegex(ValueError, 'lever arm'):
            evaluate_accuracy(*self._ap_data(with_orientation=False))
        summary, rows, _ = evaluate_accuracy(*self._ap_data(with_orientation=False, with_offset=False))
        self.assertTrue(all(r['angle_deg'] is None for r in rows))
        self.assertTrue(all(r['center_angle_error_deg'] is None for r in summary))

    def test_ap_rotation_jitter_uses_mean_matrix_for_lever_arm(self):
        visits, points, _, _ = self._ap_data()
        offset = transform(Rotation.identity(), [.1, 0, 0])
        frame_rotations = Rotation.from_euler('z', [-2., 2.], degrees=True)
        mean_matrix = frame_rotations.as_matrix().mean(0)
        goals = {point['point_id']: np.array(point['target_position_m']) for point in points}
        for point in points:
            point['target_quaternion_xyzw'] = [0, 0, 0, 1]
        for visit in visits:
            visit.position = goals[visit.point_id] + mean_matrix @ offset[:3, 3]
            visit.quaternion = frame_rotations.mean().as_quat()
            visit.mean_rotation_matrix = mean_matrix
        summary, _, _ = evaluate_accuracy(visits, points, np.eye(4), offset)
        self.assertTrue(all(row['ap_mm'] < 1e-9 for row in summary))
        for visit in visits:
            visit.mean_rotation_matrix = None
        legacy, _, _ = evaluate_accuracy(visits, points, np.eye(4), offset)
        expected_bias_mm = 100 * (1 - math.cos(math.radians(2)))
        self.assertGreater(expected_bias_mm, .06)
        self.assertAlmostEqual(legacy[0]['ap_mm'], expected_bias_mm, places=10)

    def test_ap_target_quaternion_validation_and_optional_orientation(self):
        for quaternion in [[0, 0, 0, 2], [0, 0, 0, 0], [np.nan, 0, 0, 1], [[0, 0, 0, 1]]]:
            visits, points, inverse, offset = self._ap_data()
            points[0]['target_quaternion_xyzw'] = quaternion
            with self.subTest(q=quaternion), self.assertRaises(ValueError):
                evaluate_accuracy(visits, points, inverse, offset)
        visits, points, inverse, offset = self._ap_data()
        for point in points:
            del point['target_quaternion_xyzw']
        summary, rows, _ = evaluate_accuracy(visits, points, inverse, offset)
        self.assertTrue(all(r['angle_deg'] is None for r in rows))
        self.assertTrue(all(r['center_angle_error_deg'] is None for r in summary))
        del points[0]['target_position_m']
        with self.assertRaisesRegex(ValueError, 'target_position_m'):
            evaluate_accuracy(visits, points, inverse, offset)

    def test_rp_uses_sample_standard_deviation_of_radial_distances(self):
        result = rp_statistics([[0, 0, 0], [.001, 0, 0], [.004, 0, 0]])
        radii = np.array([5/3, 2/3, 7/3])
        expected_mean = 14/9
        expected_std = math.sqrt(sum((r - expected_mean)**2 for r in radii) / 2)
        self.assertAlmostEqual(result['mean_radius_mm'], expected_mean)
        self.assertAlmostEqual(result['std_radius_mm'], expected_std)
        self.assertAlmostEqual(result['rp_mm'], expected_mean + 3 * expected_std)


if __name__ == '__main__':
    unittest.main()
