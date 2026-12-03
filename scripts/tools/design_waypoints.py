#!/usr/bin/env python3
"""在化学实验台工位内，按整机质心、台面净空和四机视线选择 24 点。"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from h2_control.model import ArmKinematics
from h2_control.geometry import SafetyGeometry, load_optics
from h2_control.ik import solve_ik
from h2_control.controller import DEFAULT_REAL_GAIN_SCALE, load_config
from h2_control.experiment import near_target_rebound_m, path_metrics, preflight
from h2_control.standing import (
    BENCH_HEIGHT_M, BENCH_XY_M, MAX_COM_SHIFT_M, MIN_SUPPORT_MARGIN_M,
    WORKCELL_MAX_M, WORKCELL_MIN_M, StandingGeometry,
)
from h2_control.trajectory import plan_approach


def design(candidates=1400, seed=1729):
    arm = ArmKinematics()
    geo = SafetyGeometry(arm)
    standing = geo.standing
    heavy = StandingGeometry(arm, hand_mass_scale=1.2)
    config = load_config()
    real_config = {**config, "velocity": (np.asarray(config["velocity"]) * DEFAULT_REAL_GAIN_SCALE).tolist()}
    optics = load_optics()
    height = standing.torso_height_m
    rng = np.random.default_rng(seed)
    pool = []
    attempts = 0
    # The low workspace sits close to the body and needs a nearly vertical forearm.
    # Give it its own joint sampling and retain a margin from the singular posture.
    strata = (
        (candidates // 7, 1.035, 1.11, .038,
         [-.22, -.38, -.54, 1.06, -.66, -.22, -.72],
         [.19, -.13, .25, 1.78, .49, .23, .27]),
        (candidates // 2, 1.10, 1.31, .070,
         [-1.06, -1.12, -1.33, -.68, -1.22, -.289, -.94],
         [1.12, .14, 1.40, 1.30, 1.22, .289, .85]),
        (candidates - candidates // 7 - candidates // 2, 1.31, 1.44, .075,
         [-1.27, -1.10, -1.42, -.68, -1.28, -.289, -.94],
         [1.08, .16, 1.42, 1.28, 1.28, .289, .85]),
    )
    for quota, ground_min, ground_max, sigma_min, lower, upper in strata:
        kept = 0
        for q in rng.uniform(lower, upper, (quota * 90, 7)):
            if kept == quota:
                break
            attempts += 1
            frames = arm.frames(q)[0]
            T = frames[-1]
            p = T[:3, 3]
            if np.any(p < WORKCELL_MIN_M) or np.any(p > WORKCELL_MAX_M):
                continue
            if not ground_min <= p[2] + height <= ground_max:
                continue
            _, _, shift, margin = heavy.metrics(q, frames)
            if shift > MAX_COM_SHIFT_M - .0015 or margin < MIN_SUPPORT_MARGIN_M + .001:
                continue
            quality = arm.quality(q)
            if quality["sigma_min"] < sigma_min or quality["limit_margin_deg"] < 16.5:
                continue
            clearance = geo.clearance(q, frames)
            if clearance < .028:
                continue
            vis = geo.camera_visibility(q, *optics, frames=frames)
            if not vis.all():
                continue
            pool.append((q, T, quality, clearance, vis))
            kept += 1
        if kept < quota:
            raise ValueError(f"Height {ground_min:.3f}–{ground_max:.3f} m: found {kept}/{quota} candidates")
    if len(pool) < 100:
        raise ValueError(f"Only {len(pool)} viable candidates")
    P = np.array([x[1][:3, 3] for x in pool])
    Q = np.array([x[0] for x in pool])
    used = []
    initial = np.array([-.30, -.56, .30, .10, 0, 0, -.20])

    def safe_edge(start, target):
        tip = arm.fk(target)[:3, 3]
        full = plan_approach(start, target, config, arm)
        for segment in full.segments:
            errors = []
            for t in np.linspace(0, segment.duration, 13):
                q = segment.sample(t)[0]
                frames = arm.frames(q)[0]
                errors.append(np.linalg.norm(frames[-1, :3, 3] - tip))
                if (geo.clearance(q, frames) < .015
                        or not geo.camera_visibility(q, *optics, frames=frames).all()):
                    return False
            if segment is full.segments[0] and near_target_rebound_m(errors) > .001:
                return False
        # Half-speed blending changes the curve as well as its duration.
        slow = plan_approach(start, target, real_config, arm)
        for path in (full, slow):
            try:
                metrics = path_metrics(path, arm, geo, config["soft_margin_deg"], .016,
                                       heavy, optics=optics)
            except ValueError:
                return False
            if metrics["near_target_rebound_m"] > .001:
                return False
        return True

    def separation():
        return np.min(np.linalg.norm(P[:, None] - P[used], axis=2), axis=1) if used else np.full(len(P), np.inf)

    def pick(scores, sources, following=None, *, revisited=False):
        for i in np.argsort(-scores):
            if not np.isfinite(scores[i]):
                break
            if not all(safe_edge(start, Q[i]) for start in sources):
                continue
            if following is not None and not safe_edge(Q[i], following):
                continue
            if revisited and not safe_edge(Q[i], Q[i]):
                continue
            used.append(int(i))
            return int(i)
        raise ValueError("No separated candidate with safe connecting motion")

    def triangle(goals, height_bands):
        indices = []
        start = initial
        for goal, (ground_min, ground_max) in zip(goals, height_bands):
            target = np.array(goal) - [0, 0, height]
            score = -np.linalg.norm((P - target) / [.30, .34, .24], axis=1)
            score[separation() < .061] = -np.inf
            outside = (P[:, 2] + height < ground_min) | (P[:, 2] + height > ground_max)
            score[outside] = -np.inf
            i = pick(score, [start], Q[indices[0]] if len(indices) == 2 else None,
                     revisited=not indices)
            indices.append(i)
            start = Q[i]
        return indices

    rp = triangle(((.039, -.28, 1.04), (.42, -.43, 1.24), (.26, -.090, 1.42)),
                  ((1.035, 1.065), (1.17, 1.33), (1.38, 1.44)))
    ap = triangle(((.12, -.31, 1.075), (.445, -.13, 1.30), (.37, -.40, 1.432)),
                  ((1.05, 1.13), (1.22, 1.38), (1.38, 1.44)))
    # Six roll/pitch bins, three yaw ranges per bin. Score spatial spread
    # together with the information for the external translation/rotation
    # and a possible three-axis correction to the marker offset.
    calib = []
    centered = P - P.mean(axis=0)
    features = np.column_stack((np.ones(len(P)), centered / .18))
    skew = np.cross(centered[:, None], np.eye(3)).transpose(0, 2, 1)
    aug = np.concatenate((np.tile(np.eye(3), (len(P), 1, 1)), -skew / .5,
                          np.array([row[1][:3, :3] for row in pool])), axis=2)
    aug_info = np.eye(9) * .15
    info = np.eye(4) * 0.03
    bins = [(roll, pitch, yaw) for roll in (-1, 1) for pitch in (-.20, 0, .20)
            for yaw in (-.67, -.28, .16)]
    for k, (roll, pitch, yaw) in enumerate(bins):
        sep = separation()
        eligible = ((Q[:, 4] * roll > .22) & (abs(Q[:, 5] - pitch) < .105)
                    & (abs(Q[:, 6] - yaw) < .215) & (sep > .032))
        spatial = np.einsum("ni,ij,nj->n", features, np.linalg.inv(info), features)
        offset_info = np.linalg.slogdet(np.eye(3) + aug @ np.linalg.solve(aug_info, aug.transpose(0, 2, 1)))[1]
        scores = np.log1p(spatial) + .35 * offset_info + 8 * np.minimum(sep, .14)
        scores[~eligible] = -np.inf
        starts = [Q[calib[-1]]] if calib else [initial, Q[rp[-1]]]
        i = pick(scores, starts, Q[ap[0]] if k == len(bins) - 1 else None)
        calib.append(i)
        info += np.outer(features[i], features[i])
        aug_info += aug[i].T @ aug[i]

    def records(indices, names, trials):
        out = []
        for i, name in zip(indices, names):
            q, T, quality, clearance, vis = pool[i]
            xy, delta, shift, margin = standing.metrics(q)
            _, _, heavy_shift, heavy_margin = heavy.metrics(q)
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
                    ground_height_m=float(T[2, 3] + standing.torso_height_m),
                    com_ground_xy_m=xy.tolist(),
                    com_shift_xy_mm=(delta * 1000).tolist(),
                    com_shift_mm=shift * 1000,
                    support_margin_mm=margin * 1000,
                    com_shift_with_20pct_hand_mm=heavy_shift * 1000,
                    support_margin_with_20pct_hand_mm=heavy_margin * 1000,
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
    result = dict(
        schema_version=2,
        base_link="torso_link",
        tcp_link=arm.tcp_link,
        units="m,rad",
        selection_seed=seed,
        candidate_count=len(pool),
        attempts=attempts,
        initial_q_rad=initial.tolist(),
        workcell=dict(torso_bounds_m=[WORKCELL_MIN_M.tolist(), WORKCELL_MAX_M.tolist()],
                      torso_height_m=standing.torso_height_m, bench_height_m=BENCH_HEIGHT_M,
                      bench_xy_m=BENCH_XY_M.tolist(), mass_kg=standing.mass_kg,
                      zero_com_xy_m=standing.zero_com[:2].tolist(),
                      support_polygon_xy_m=standing.support_xy.tolist(),
                      sole_contacts_torso_m=[f.tolist() for f in standing.feet],
                      max_com_shift_mm=MAX_COM_SHIFT_M * 1000,
                      min_support_margin_mm=MIN_SUPPORT_MARGIN_M * 1000,
                      min_clearance_mm=config["clearance_m"] * 1000,
                      min_limit_margin_deg=config["soft_margin_deg"]),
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
            ground_height_range_m=[min(x["ground_height_m"] for x in allrows),
                                   max(x["ground_height_m"] for x in allrows)],
            min_support_margin_mm=min(x["support_margin_mm"] for x in allrows),
            max_com_shift_mm=max(x["com_shift_mm"] for x in allrows),
            max_com_shift_with_20pct_hand_mm=max(x["com_shift_with_20pct_hand_mm"] for x in allrows),
        ),
        **rows,
    )
    result["paths"] = dict(
        sim=preflight(result, config, hand_mass_scale=1.2, check_optics=True),
        continuous_order=preflight(result, real_config, reset_between_stages=False, check_optics=True),
    )
    if any(p["max_rebound_after_tcp_within_5mm_mm"] > 1.0 for p in result["paths"].values()):
        raise ValueError("Final trajectory returns past the near-target envelope")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=int, default=1400)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--out", type=Path, default=ROOT / "config/waypoints.json")
    a = p.parse_args()
    result = design(a.candidates, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(geometry=result["geometry"], paths=result["paths"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
