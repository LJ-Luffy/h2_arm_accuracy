#!/usr/bin/env python3
"""复核坐标、惯量、点位净空和四相机视线。"""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from build_models import DEFAULT_CONFIG, bracket_data, integrated, load_config, model_bounds, mujoco_model
from h2_accuracy.io_utils import extract_visits
from h2_accuracy.kinematics import ArmModel, WRIST
from h2_control.controller import DEFAULT_REAL_GAIN_SCALE, load_config as controller_config
from h2_control.experiment import preflight, read_waypoints
from h2_control.geometry import SafetyGeometry, load_optics
from h2_control.model import ArmKinematics
from h2_control.standing import MAX_COM_SHIFT_M, WORKCELL_MAX_M, WORKCELL_MIN_M, StandingGeometry
from h2_sim.runtime import ArmSimulation


def validate(samples=20):
    fixed = ArmSimulation()
    arm = ArmKinematics()
    assembly = bracket_data()
    mount = load_config(DEFAULT_CONFIG)
    source = integrated(mount, assembly=assembly)
    full_arm = ArmModel(ROOT / 'models/assembled/H2_wuji_hand2.urdf')
    xml = mujoco_model(source, model_bounds(assembly), assembly, mount)
    full = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
    data = mujoco.MjData(full)

    rng = np.random.default_rng(20261203)
    errors = {'fk_m': 0., 'gravity_nm': 0., 'mass_matrix': 0., 'finger_gravity_nm': 0.}
    for _ in range(samples):
        q = rng.uniform(arm.lower + .1, arm.upper - .1)
        gravity = Rotation.from_rotvec(rng.uniform(-.4, .4, 3)).apply([0, 0, -9.81])
        fixed.model.opt.gravity[:] = full.opt.gravity[:] = gravity
        fixed.reset(q)
        data.qpos[:7], data.qpos[7:] = q, 0
        mujoco.mj_forward(full, data)
        np.testing.assert_allclose(arm.fk(q)[:3, :3], data.body(WRIST).xmat.reshape(3, 3), atol=1e-12)
        M = np.empty((full.nv, full.nv))
        mujoco.mj_fullM(full, data, M)

        errors['fk_m'] = max(errors['fk_m'], np.linalg.norm(arm.fk(q)[:3, 3] - data.body(WRIST).xpos))
        errors['gravity_nm'] = max(errors['gravity_nm'],
            np.max(abs(arm.gravity(q, gravity) - fixed.data.qfrc_bias)),
            np.max(abs(arm.gravity(q, gravity) - data.qfrc_bias[:7])))
        errors['mass_matrix'] = max(errors['mass_matrix'], np.max(abs(arm.mass_matrix(q) - M[:7, :7])))
        for j in range(7, full.njnt):
            data.qpos[full.jnt_qposadr[j]] = np.dot(full.jnt_range[j], [.31, .69])
        mujoco.mj_forward(full, data)
        fingers = {full.joint(j).name: data.qpos[full.jnt_qposadr[j]] for j in range(7, full.njnt)}
        errors['finger_gravity_nm'] = max(errors['finger_gravity_nm'],
            np.max(abs(full_arm.gravity_torque(q, gravity, fingers) - data.qfrc_bias[:7])))

    if max(errors.values()) > 1e-9 or any(w.number for w in (*fixed.data.warning, *data.warning)):
        raise RuntimeError(errors)
    return dict(random_samples=samples, max_errors=errors)


def waypoint_checks(results=None):
    data = read_waypoints()
    arm = ArmKinematics()
    geometry = SafetyGeometry(arm)
    offset, cameras, markers = load_optics()
    poses = [(point['point_id'], np.asarray(point['q_target_rad']))
             for stage in ('rp', 'calib', 'ap') for point in data[stage]]
    report = {}

    def check(points, standing):
        gap, margin, counts, shifts, supports = [], [], [], [], []
        for name, q in points:
            frames = arm.frames(q)[0]
            p = frames[-1, :3, 3]
            if np.any(p < WORKCELL_MIN_M) or np.any(p > WORKCELL_MAX_M):
                raise ValueError(f'{name}：TCP 超出工位 {p}')
            gap.append(geometry.clearance(q, frames) * 1000)
            margin.append(arm.limit_margin_deg(q))
            _, _, shift, support = standing.metrics(q, frames)
            shifts.append(shift * 1000)
            supports.append(support * 1000)
            visible = geometry.camera_visibility(q, offset, cameras, markers)
            counts.append(int(visible.sum()))
            if (not visible.all() or gap[-1] < 25 or margin[-1] < 15
                    or shift >= MAX_COM_SHIFT_M or support <= 0):
                raise ValueError(f'{name}：净空 {gap[-1]:.2f} mm，限位余量 {margin[-1]:.2f}°，'
                                 f'视线 {counts[-1]}/16，质心偏移 {shifts[-1]:.2f} mm')
        return dict(poses=len(points), min_clearance_mm=min(gap), min_limit_margin_deg=min(margin),
                    com_shift_range_mm=[min(shifts), max(shifts)], min_support_margin_mm=min(supports),
                    visible_pairs=sum(counts), possible_pairs=len(points) * len(cameras) * len(markers))

    scale = yaml.safe_load((ROOT / 'config/sim_physics.yaml').read_text())['perturbed']['hand_mass_scale']
    report['targets'] = check(poses, geometry.standing)
    cfg = controller_config()
    report['sim_paths'] = preflight(data, cfg, hand_mass_scale=scale)
    cfg['velocity'] = (np.asarray(cfg['velocity']) * DEFAULT_REAL_GAIN_SCALE).tolist()
    report['real_order_paths'] = preflight(data, cfg, reset_between_stages=False)
    if results:
        run = json.loads((results / 'run.json').read_text())
        loaded = StandingGeometry(arm, run['physics']['hand_mass_scale'])
        measured = []
        for stage in ('rp', 'calib', 'ap'):
            folder = results / stage
            visits = extract_visits(folder / 'mocap.csv', folder / 'events.csv', folder / 'joints.csv', stage=stage)
            measured.extend((f'{v.stage}/{v.point_id}/{v.trial}', v.q) for v in visits)
        report['measured_window_means'] = check(measured, loaded)
        actual = dict(
            max_com_shift_mm=max(v['max_simulated_com_shift_mm'] for v in run['visits']),
            min_support_margin_mm=min(v['min_simulated_support_margin_mm'] for v in run['visits']),
        )
        if actual['max_com_shift_mm'] >= MAX_COM_SHIFT_M * 1000 or actual['min_support_margin_mm'] <= 0:
            raise ValueError(f'闭环轨迹质心越界：{actual}')
        report['simulated_motion_100hz'] = actual
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--results', type=Path, help='复核仿真日志中各取窗的平均关节姿态')
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('--samples 须为正数')
    print(json.dumps(dict(model=validate(args.samples), **waypoint_checks(args.results)), indent=2))


if __name__ == '__main__':
    main()
