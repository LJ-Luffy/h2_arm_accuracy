"""外参 T_world_torso 左乘胸系点得到动捕世界坐标，线性单位 m。"""
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .repeatability import write_table
from .kinematics import unit_quaternion


def validate_transform(value, name):
    try:
        t = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: expected finite 4x4 matrix") from exc
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError(f"{name}: expected finite 4x4 matrix")
    r = t[:3, :3]
    if (not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-7, rtol=0)
            or not np.isclose(np.linalg.det(r), 1, atol=1e-7, rtol=0)):
        raise ValueError(f"{name}: invalid rigid transform")
    return t


def _positions(values, name):
    p = np.asarray(values, dtype=float)
    if (p.ndim != 2 or p.shape[1] != 3 or len(p) < 3
            or not np.isfinite(p).all()):
        raise ValueError(f"{name}: need at least 3 finite XYZ points")
    singular = np.linalg.svd(p - p.mean(axis=0), compute_uv=False)
    if singular[0] < 1e-8 or singular[1] < singular[0] * 1e-5:
        raise ValueError(f"{name}: geometry is collinear or collapsed")
    return p


def _rotations(values, count, name):
    matrices = np.asarray(values, dtype=float)
    if matrices.shape != (count, 3, 3) or not np.isfinite(matrices).all():
        raise ValueError(f'{name}: expected {count} finite 3x3 rotation matrices')
    if (not np.allclose(matrices.swapaxes(1, 2) @ matrices, np.eye(3), atol=1e-7, rtol=0)
            or not np.allclose(np.linalg.det(matrices), 1, atol=1e-7, rtol=0)):
        raise ValueError(f'{name}: matrices must be proper orthonormal rotations (det=+1)')
    return Rotation.from_matrix(matrices)


def fit_transform(source, target, source_rotations=None, target_rotations=None,
                  orientation_weight=0.0):
    """Kabsch 无尺度配准。精修权重为 m/rad，旋转参数使用弧度。"""
    src = _positions(source, "torso")
    dst = _positions(target, "world")
    if src.shape != dst.shape or orientation_weight < 0 or not np.isfinite(orientation_weight):
        raise ValueError("check correspondence count and orientation weight")
    a, b = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - a).T @ (dst - b))
    reflection = np.eye(3)
    reflection[-1, -1] = np.linalg.det(vt.T @ u.T)
    r = vt.T @ reflection @ u.T
    # Centering leaves the optimal translation analytic for each trial rotation.
    if orientation_weight:
        if source_rotations is None or target_rotations is None:
            raise ValueError("orientation refinement requires every rigid-body quaternion")
        sr = _rotations(source_rotations, len(src), 'torso orientations')
        dr = _rotations(target_rotations, len(dst), 'world orientations')

        def residual(v):
            rot = Rotation.from_rotvec(v)
            xyz = rot.apply(src - a) - (dst - b)
            angle = ((dr.inv() * rot) * sr).as_rotvec()
            return np.r_[xyz.ravel(), orientation_weight * angle.ravel()]

        fit = least_squares(residual, Rotation.from_matrix(r).as_rotvec())
        if not fit.success:
            raise ValueError(f"pose refinement failed: {fit.message}")
        r = Rotation.from_rotvec(fit.x).as_matrix()
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = b - r @ a
    return t


def _angle_deg(reference, prediction):
    return np.degrees((Rotation.from_matrix(reference).inv()
                       * Rotation.from_matrix(prediction)).magnitude())


def calibrate(visits, model, tcp_link, T_tcp_rb, orientation_weight=0.0):
    T_tcp_rb = validate_transform(T_tcp_rb, 'T_tcp_rb')
    samples = [v for v in visits if v.stage == "calib"]
    if (not 15 <= len(samples) <= 18 or len({v.point_id for v in samples}) != len(samples)
            or any(v.trial != 1 for v in samples)):
        raise ValueError("calibration requires 15..18 distinct point IDs, one trial=1 visit per pose")
    if any(v.q is None and getattr(v, 'joint_samples', None) is None for v in samples):
        raise ValueError("every calibration visit requires synchronized measured joint angles")
    predictions = []
    for visit in samples:
        joint_samples = getattr(visit, 'joint_samples', None)
        if joint_samples is None:
            predictions.append(model.predict_rb(visit.q, T_tcp_rb, tcp_link))
            continue
        joint_samples = np.asarray(joint_samples, dtype=float)
        if (joint_samples.ndim != 2 or joint_samples.shape[1] != 7
                or not len(joint_samples) or not np.isfinite(joint_samples).all()):
            raise ValueError(f'{visit.point_id}: joint_samples must contain finite Nx7 measured angles')
        # FK is nonlinear: evaluate every valid feedback sample before averaging,
        # matching the mocap window rather than applying FK to average angles.
        frame_poses = np.stack([model.predict_rb(q, T_tcp_rb, tcp_link) for q in joint_samples])
        predicted = np.eye(4)
        predicted[:3, 3] = frame_poses[:, :3, 3].mean(axis=0)
        predicted[:3, :3] = Rotation.from_matrix(frame_poses[:, :3, :3]).mean().as_matrix()
        predictions.append(predicted)
    predictions = np.stack(predictions)
    src, sr = predictions[:, :3, 3], predictions[:, :3, :3]
    dst = np.asarray([v.position for v in samples])
    poses = predictions[:, :3].reshape(len(samples), -1)
    if len(np.unique(np.round(poses, decimals=8), axis=0)) < len(src):
        raise ValueError("calibration poses must be distinct")
    dr = [None if v.quaternion is None else Rotation.from_quat(
        unit_quaternion(v.quaternion, f'{v.point_id} observed quaternion')).as_matrix()
          for v in samples]
    if orientation_weight and any(x is None for x in dr):
        raise ValueError("all calibration poses need quaternions for orientation refinement")

    def solve(indices):
        observed = [dr[i] for i in indices] if orientation_weight else None
        return fit_transform(src[indices], dst[indices], sr[indices], observed, orientation_weight)

    indices = np.arange(len(samples))
    t = solve(indices)
    rows = []
    for i, visit in enumerate(samples):
        held = solve(indices[indices != i])
        row = dict(point_id=visit.point_id, n_frames=visit.n_frames)
        for prefix, transform in [("", t), ("loocv_", held)]:
            diff = (dst[i] - (transform[:3, :3] @ src[i] + transform[:3, 3])) * 1000
            for axis, value in zip("xyz", diff):
                row[f"{prefix}d{axis}_mm"] = float(value)
            row[f"{prefix}error_mm"] = float(np.linalg.norm(diff))
            row[f"{prefix}angle_deg"] = (None if dr[i] is None else
                                          float(_angle_deg(dr[i], transform[:3, :3] @ sr[i])))
        rows.append(row)
    result = dict(schema_version=1, calibrated=True, tcp_link=tcp_link,
                  T_tcp_rb=np.asarray(T_tcp_rb).tolist(),
                  T_world_torso=t.tolist(), T_torso_world=np.linalg.inv(t).tolist(),
                  convention="p_world = T_world_torso @ p_torso (homogeneous column, meters)",
                  residual_convention="measured_world - predicted_world (mm)",
                  n_poses=len(samples), orientation_weight_m_per_rad=float(orientation_weight))
    for prefix in ["", "loocv_"]:
        errors = np.array([row[f"{prefix}error_mm"] for row in rows])
        result[f"{prefix}rmse_mm"] = float(np.sqrt(np.mean(errors ** 2)))
        result[f"{prefix}max_error_mm"] = float(errors.max())
    result["residuals"] = rows
    return result


def save_calibration(result, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "calib_residuals.csv", result["residuals"])
    (out / "world_to_torso_calib.yaml").write_text(
        yaml.safe_dump(result, sort_keys=False), encoding="utf-8")


def load_calibration(path, tcp_link, T_tcp_rb, *, rigid_body=None):
    with open(path, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict) or cfg.get("calibrated") is not True:
        raise ValueError("AP requires a fitted calibration result")
    recorded_body = cfg.get("rigid_body")
    if rigid_body and recorded_body and rigid_body != recorded_body:
        raise ValueError(f"AP rigid body {rigid_body!r} differs from calibration {recorded_body!r}")
    saved_offset = validate_transform(cfg.get("T_tcp_rb"), "calibration T_tcp_rb")
    if cfg.get("tcp_link") != tcp_link or not np.allclose(saved_offset, T_tcp_rb, atol=1e-9, rtol=0):
        raise ValueError("TCP frame or rigid-body offset changed since calibration")
    forward = validate_transform(cfg.get("T_world_torso"), "T_world_torso")
    inverse = validate_transform(cfg.get("T_torso_world"), "T_torso_world")
    if not np.allclose(forward @ inverse, np.eye(4), atol=1e-7, rtol=0):
        raise ValueError("calibration matrices are not inverses")
    return inverse
