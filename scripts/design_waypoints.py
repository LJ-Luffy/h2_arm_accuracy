#!/usr/bin/env python3
"""Deterministic representative zones + greedy D-optimal 18-pose design."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2_control.model import ArmKinematics, ROOT
from h2_control.geometry import SafetyGeometry
from h2_control.ik import solve_ik
from h2_accuracy.kinematics import read_offset


def design(candidates=700, seed=1729):
    arm = ArmKinematics()
    geo = SafetyGeometry(arm)
    _, offset = read_offset(ROOT / "config/tcp_marker_offset_wuji2.yaml")
    optical = yaml.safe_load((ROOT / "config/cameras_sim.yaml").read_text())
    rng = np.random.default_rng(seed)
    pool = []
    attempts = 0
    while len(pool) < candidates and attempts < candidates * 40:
        attempts += 1
        q = rng.uniform(
            [-1.5, -1.05, -0.85, -0.25, -0.8, -0.28, -0.7],
            [-0.2, -0.2, 0.85, 1.15, 0.8, 0.28, 0.7],
        )
        T = arm.fk(q)
        p = T[:3, 3]
        quality = arm.quality(q)
        if not (0.20 < p[0] < 0.56 and -0.66 < p[1] < -0.23 and 0.03 < p[2] < 0.57):
            continue
        if quality["sigma_min"] < 0.10 or quality["limit_margin_deg"] < 16:
            continue
        clearance = geo.clearance(q)
        if clearance < 0.025:
            continue
        vis = geo.camera_visibility(
            q,
            offset,
            **{"cameras": optical["cameras"], "markers": optical["markers_m"]},
        )
        if vis.sum(axis=0).min() < 2 or vis.sum(axis=1).min() < 3:
            continue
        pool.append((q, T, quality, clearance, vis))
    if len(pool) < 100:
        raise ValueError(f"Only {len(pool)} viable candidates")
    P = np.array([x[1][:3, 3] for x in pool])
    Q = np.array([x[0] for x in pool])
    used = []

    def nearest(goal, avoid_distance=0.07):
        dist = np.linalg.norm(P - np.array(goal), axis=1)
        if used:
            dist[
                np.min(np.linalg.norm(P[:, None] - P[used], axis=2), axis=1)
                < avoid_distance
            ] = np.inf
        i = int(np.argmin(dist))
        used.append(i)
        return i

    rp = [
        nearest(p)
        for p in ([0.28, -0.31, 0.09], [0.44, -0.4, 0.27], [0.35, -0.56, 0.48])
    ]
    ap = [
        nearest(p)
        for p in ([0.43, -0.3, 0.12], [0.29, -0.54, 0.27], [0.47, -0.38, 0.46])
    ]
    # Balanced orientation excitation: six roll/pitch bins, three wrist yaw
    # signs per bin. Spatial determinant + maximin separation within each bin.
    calib = []
    features = np.column_stack((np.ones(len(P)), (P - P.mean(axis=0)) / 0.2))
    info = np.eye(4) * 0.03
    for roll_sign in (-1, 1):
        for pitch_level in (-1, 0, 1):
            for yaw_level in (-1, 0, 1):
                eligible = (
                    (Q[:, 4] * roll_sign > 0.2)
                    & (abs(Q[:, 5] - 0.20 * pitch_level) < 0.10)
                    & (abs(Q[:, 6] - 0.5 * yaw_level) < 0.24)
                )
                sep = np.min(np.linalg.norm(P[:, None] - P[used], axis=2), axis=1)
                eligible &= sep > 0.035
                scores = np.einsum(
                    "ni,ij,nj->n", features, np.linalg.inv(info), features
                )
                scores += 2 * np.minimum(sep, 0.2) / 0.2
                scores[~eligible] = -np.inf
                if not np.isfinite(scores).any():
                    raise ValueError(
                        "Insufficient orientation bins; increase candidates"
                    )
                i = int(scores.argmax())
                used.append(i)
                calib.append(i)
                info += np.outer(features[i], features[i])

    def records(indices, names, trials):
        out = []
        for i, name in zip(indices, names):
            q, T, quality, clearance, vis = pool[i]
            # Solve from a genuinely displaced seed; verify independently of FK sampling.
            solution = solve_ik(
                T,
                q + np.array([0.03, -0.02, 0.01, 0.02, -0.01, 0.01, 0.01]),
                model=arm,
                starts=2,
                secondary=False,
            )
            out.append(
                dict(
                    point_id=name,
                    trials=trials,
                    q_target_rad=q.tolist(),
                    target_position_m=T[:3, 3].tolist(),
                    target_quaternion_xyzw=Rotation.from_matrix(T[:3, :3])
                    .as_quat()
                    .tolist(),
                    **quality,
                    clearance_mm=clearance * 1000,
                    visible_markers_per_camera=vis.sum(axis=1).tolist(),
                    camera_count_per_marker=vis.sum(axis=0).tolist(),
                    ik_position_error_m=solution.position_error_m,
                    ik_orientation_error_rad=solution.orientation_error_rad,
                )
            )
        return out

    K = P[calib]
    sv = np.linalg.svd(K - K.mean(axis=0), compute_uv=False)
    rotations = np.array(
        [Rotation.from_matrix(pool[i][1][:3, :3]).as_rotvec() for i in calib]
    )
    rsv = np.linalg.svd(rotations - rotations.mean(axis=0), compute_uv=False)
    H = []
    for i, p in zip(calib, K - K.mean(axis=0)):
        x, y, z = p
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        H.append(np.column_stack((np.eye(3), -skew / 0.5, pool[i][1][:3, :3])))
    hsv = np.linalg.svd(np.vstack(H), compute_uv=False)
    rows = dict(
        rp=records(rp, "ABC", 20),
        calib=records(calib, [f"K{i:02d}" for i in range(1, 19)], 1),
        ap=records(ap, "DEF", 20),
    )
    allrows = sum(rows.values(), [])
    return dict(
        schema_version=1,
        base_link="torso_link",
        tcp_link=arm.tcp_link,
        units="m,rad",
        selection_seed=seed,
        candidate_count=len(pool),
        attempts=attempts,
        visibility_status="hypothetical cameras, exact STEP bracket, nominal unmeasured sphere seating; revalidate on hardware",
        offset_config="config/tcp_marker_offset_wuji2.yaml",
        initial_q_rad=[-0.65, -0.55, 0, 0.4, 0, 0, 0],
        geometry=dict(
            span_m=np.ptp(P[used], axis=0).tolist(),
            calibration_span_m=np.ptp(K, axis=0).tolist(),
            calibration_singular_values_m=sv.tolist(),
            calibration_condition_number=float(sv[0] / sv[-1]),
            orientation_rotvec_singular_values_rad=rsv.tolist(),
            augmented_offset_singular_values=hsv.tolist(),
            augmented_offset_condition_number=float(hsv[0] / hsv[-1]),
            wrist_angle_span_deg=np.rad2deg(np.ptp(Q[calib, 4:], axis=0)).tolist(),
            min_limit_margin_deg=min(x["limit_margin_deg"] for x in allrows),
            min_clearance_mm=min(x["clearance_mm"] for x in allrows),
        ),
        **rows,
    ), P


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=int, default=1400)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--out", type=Path, default=ROOT / "config/waypoints_h2_wuji2.json")
    a = p.parse_args()
    result, envelope = design(a.candidates, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    cache = ROOT / "data/processed/design"
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "workspace.npy", envelope)
    print(json.dumps(result["geometry"], indent=2), flush=True)


if __name__ == "__main__":
    main()
