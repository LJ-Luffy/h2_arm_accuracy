"""阶段 3：实测四球刚体还原为胸部系 TCP，再与胸部系指令点比较。"""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .calibration import validate_transform
from .kinematics import unit_quaternion
from .repeatability import group_trials, plot_axes, rp_statistics, write_table


def _measured_tcp(visit, T_torso_world, T_rb_tcp):
    p = np.asarray(visit.position, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError(f'{visit.point_id}/{visit.trial}: measured position must be finite XYZ')
    observed = None
    if visit.quaternion is None:
        if np.linalg.norm(T_rb_tcp[:3, 3]) > 1e-12:
            raise ValueError(f"{visit.point_id}/{visit.trial}: nonzero lever arm needs RB orientation")
    else:
        r_world_rb = Rotation.from_quat(unit_quaternion(
            visit.quaternion, f'{visit.point_id}/{visit.trial} observed quaternion')).as_matrix()
        # E[p + R l] = E[p] + E[R] l. A Markley mean rotation is suitable for
        # orientation statistics, but projecting E[R] to SO(3) biases the TCP
        # position whenever the bracket rotates slightly during the window.
        mean_rotation = getattr(visit, 'mean_rotation_matrix', None)
        if mean_rotation is None:
            mean_rotation = r_world_rb
        mean_rotation = np.asarray(mean_rotation, dtype=float)
        if mean_rotation.shape != (3, 3) or not np.isfinite(mean_rotation).all():
            raise ValueError(f'{visit.point_id}/{visit.trial}: invalid mean RB rotation matrix')
        p = p + mean_rotation @ T_rb_tcp[:3, 3]
        observed = Rotation.from_matrix(T_torso_world[:3, :3] @ r_world_rb @ T_rb_tcp[:3, :3])
    return T_torso_world[:3, :3] @ p + T_torso_world[:3, 3], observed


def evaluate_accuracy(visits, waypoints_ap, T_torso_world, T_tcp_rb, *, repeats=20):
    T_torso_world = validate_transform(T_torso_world, "T_torso_world")
    T_rb_tcp = np.linalg.inv(validate_transform(T_tcp_rb, "T_tcp_rb"))
    groups = group_trials(visits, "ap", repeats=repeats)
    if (not isinstance(waypoints_ap, list)
            or any(not isinstance(w, dict) or not isinstance(w.get('point_id'), str)
                   or not w['point_id'] for w in waypoints_ap)):
        raise ValueError('AP waypoints must be a list with nonempty string point_id values')
    targets = {w["point_id"]: w for w in waypoints_ap}
    if len(waypoints_ap) != 3 or set(groups) != set(targets):
        raise ValueError("AP needs exactly three waypoint IDs matching the arrival log")
    summary, rows, distances = [], [], []
    centers, commanded = {}, {}
    for name, group in groups.items():
        target = np.asarray(targets[name].get("target_position_m"), dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError(f"{name}: missing or invalid target_position_m in torso frame")
        cmd_quat = targets[name].get("target_quaternion_xyzw")
        cmd = None if cmd_quat is None else Rotation.from_quat(
            unit_quaternion(cmd_quat, f'{name} target_quaternion_xyzw'))
        measured = [_measured_tcp(v, T_torso_world, T_rb_tcp) for v in group]
        p = np.array([xyz for xyz, rot in measured])
        center = p.mean(axis=0)
        diff = (center - target) * 1000
        row = dict(point_id=name, **rp_statistics(p), ap_mm=np.linalg.norm(diff))
        for axis, goal, deviation in zip("xyz", target, diff):
            row[f"target_{axis}_m"] = goal
            row[f"d{axis}_mm"] = deviation
            row[f"abs_d{axis}_mm"] = abs(deviation)
        for visit, (xyz, rot) in zip(group, measured):
            err = (xyz - target) * 1000
            single = dict(point_id=name, trial=visit.trial, n_frames=visit.n_frames,
                          error_mm=np.linalg.norm(err), angle_deg=None)
            if cmd is not None and rot is not None:
                single["angle_deg"] = np.degrees((cmd.inv() * rot).magnitude())
            for axis, pos, delta in zip("xyz", xyz, err):
                single[f"tcp_torso_{axis}_m"] = pos
                single[f"d{axis}_mm"] = delta
            rows.append(single)
        row["center_angle_error_deg"] = None
        if cmd is not None and all(rot is not None for _, rot in measured):
            mean_rot = Rotation.from_quat([rot.as_quat() for _, rot in measured]).mean()
            row["center_angle_error_deg"] = np.degrees((cmd.inv() * mean_rot).magnitude())
        summary.append(row)
        centers[name], commanded[name] = center, target

    for a, b in combinations(groups, 2):
        actual = np.linalg.norm(centers[a] - centers[b]) * 1000
        desired = np.linalg.norm(commanded[a] - commanded[b]) * 1000
        if desired < 1e-8:
            raise ValueError(f"AP points {a} and {b} have the same target position")
        distances.append(dict(point_a=a, point_b=b, measured_mm=actual, target_mm=desired,
                              ad_mm=actual - desired, abs_ad_mm=abs(actual - desired)))
    return summary, rows, distances


def save_accuracy(visits, waypoints_ap, T_torso_world, T_tcp_rb, out, *, repeats=20):
    summary, rows, distances = evaluate_accuracy(visits, waypoints_ap, T_torso_world, T_tcp_rb, repeats=repeats)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "ap_summary.csv", summary)
    write_table(out / "ap_visits.csv", rows)
    write_table(out / "ap_distances.csv", distances)
    plot_axes(rows, "d{}_mm", "error vs target", out / "ap_errors.png")
    return summary
