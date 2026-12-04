#!/usr/bin/env python3
"""在化学实验台工位内选择掌心朝内或朝下、四球成像分离的 24 点。"""

import argparse
import json
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from h2_control.controller import DEFAULT_REAL_GAIN_SCALE, load_config
from h2_control.experiment import (
    MAX_BACK_OF_HAND_Y, MAX_CALIB_CONDITION, MIN_BACK_OF_HAND_Z, MIN_POINT_CLEARANCE_M,
    MIN_POINT_LIMIT_MARGIN_DEG, STAGES, acceptable_observation, near_target_rebound_m,
    path_metrics, preflight, waypoint_joint_bounds,
)
from h2_control.geometry import (
    MAX_CAMERA_INCIDENCE_DEG, MIN_CAMERA_SEPARATION_DIAMETERS, SafetyGeometry, load_optics,
)
from h2_control.ik import solve_ik
from h2_control.model import ArmKinematics
from h2_control.standing import (
    BENCH_HEIGHT_M, BENCH_XY_M, MAX_COM_SHIFT_M, MIN_SUPPORT_MARGIN_M,
    WORKCELL_MAX_M, WORKCELL_MIN_M, StandingGeometry,
)
from h2_control.trajectory import plan_approach


def design(candidates=1400, seed=1729):
    if candidates < 100:
        raise ValueError("At least 100 candidates are required")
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
    lower, upper = waypoint_joint_bounds("calib")
    # Low points require a steep forearm near the front edge of the bench.
    strata = (
        (candidates // 5, 1.045, 1.115, .038,
         np.maximum(lower, [-16, -26, -35, 61, -45, -15, -25]),
         np.minimum(upper, [13, -5, 23, 90, 15, 15, 25])),
        (candidates // 2, 1.115, 1.310, .070, lower, upper),
        (candidates - candidates // 5 - candidates // 2, 1.310, 1.437, .075, lower, upper),
    )
    for quota, ground_min, ground_max, sigma_min, lo, hi in strata:
        kept = 0
        for q in np.deg2rad(rng.uniform(lo, hi, (quota * 100, 7))):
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
            if arm.limit_margin_deg(q) < MIN_POINT_LIMIT_MARGIN_DEG:
                continue
            if any(shift >= MAX_COM_SHIFT_M or margin < MIN_SUPPORT_MARGIN_M
                   for _, _, shift, margin in (standing.metrics(q, frames), heavy.metrics(q, frames))):
                continue
            observation = geo.camera_observation_quality(q, *optics, frames=frames)
            if not acceptable_observation(observation):
                continue
            quality = arm.quality(q)
            if quality["sigma_min"] < sigma_min:
                continue
            clearance = geo.clearance(q, frames)
            if clearance < MIN_POINT_CLEARANCE_M:
                continue
            vis = geo.camera_visibility(q, *optics, frames=frames)
            if not vis.all():
                continue
            pool.append((q, T, quality, clearance, vis, observation))
            kept += 1
        if kept < quota:
            raise ValueError(f"Height {ground_min:.3f}–{ground_max:.3f} m: found {kept}/{quota} candidates")
    P = np.array([row[1][:3, 3] for row in pool])
    Q = np.array([row[0] for row in pool])
    ground = P[:, 2] + height
    used = []
    initial = np.array([-.30, -.56, .30, .10, 0, 0, -.20])

    @lru_cache(maxsize=None)
    def safe_edge_cached(start, target):
        path = plan_approach(start, target, config)
        tip = arm.fk(target)[:3, 3]
        errors = []
        for t in np.linspace(0, path.duration, 21):
            q = path.sample(t)[0]
            frames = arm.frames(q)[0]
            errors.append(np.linalg.norm(frames[-1, :3, 3] - tip))
            if (geo.clearance(q, frames) < .016
                    or not geo.camera_visibility(q, *optics, frames=frames).all()):
                return False
        if near_target_rebound_m(errors) > 1e-6:
            return False
        try:
            checked = path_metrics(path, arm, geo, config["soft_margin_deg"], config["clearance_m"],
                                   heavy, optics=optics)
        except ValueError:
            return False
        return checked["near_target_rebound_m"] <= 1e-6

    def safe_edge(start, target):
        return safe_edge_cached(tuple(start), tuple(target))

    def separation():
        if not used:
            return np.full(len(P), np.inf)
        return np.min(np.linalg.norm(P[:, None] - P[used], axis=2), axis=1)

    def pick(scores, sources, targets=()):
        for i in np.argsort(-scores, kind="stable"):
            if not np.isfinite(scores[i]):
                break
            if all(safe_edge(start, Q[i]) for start in sources) and all(safe_edge(Q[i], q) for q in targets):
                used.append(int(i))
                return int(i)
        raise ValueError("No separated candidate with safe connecting motion")

    def triangle(goals, height_bands, incoming=()):
        indices = []
        lo, hi = np.deg2rad(waypoint_joint_bounds("rp"))
        joint_ok = np.all((lo <= Q) & (Q <= hi), axis=1)
        for goal, (zmin, zmax) in zip(goals, height_bands):
            target = np.array(goal) - [0, 0, height]
            score = -np.linalg.norm((P - target) / [.30, .28, .24], axis=1)
            score[~joint_ok | (separation() < .061) | (ground < zmin) | (ground > zmax)] = -np.inf
            sources = [initial, *(Q[j] for j in indices)] if indices else [initial, *incoming]
            i = pick(score, sources, [Q[j] for j in indices])
            indices.append(i)
        return indices

    rp = triangle(((.045, -.27, 1.05), (.43, -.44, 1.23), (.26, -.14, 1.428)),
                  ((1.045, 1.067), (1.17, 1.32), (1.38, 1.437)))
    ap = triangle(((.14, -.32, 1.09), (.43, -.18, 1.28), (.36, -.39, 1.432)),
                  ((1.06, 1.16), (1.21, 1.37), (1.38, 1.437)), [Q[rp[-1]]])
    # Balance height strata and maximize spatial information for T_world_torso.
    # Step CAD / Motive measure T_tcp_rb independently.
    calib = []
    features = np.column_stack((np.ones(len(P)), (P - P.mean(axis=0)) / .18))
    info = np.eye(4) * .03
    calib_bands = [(1.045, 1.175), (1.175, 1.318), (1.318, 1.437)]
    for k, (zmin, zmax) in enumerate(band for band in calib_bands for _ in range(6)):
        sep = separation()
        spatial = np.einsum("ni,ij,nj->n", features, np.linalg.inv(info), features)
        scores = np.log1p(spatial) + 3 * np.minimum(sep, .13)
        scores[(sep < .038) | (ground < zmin) | (ground > zmax)] = -np.inf
        starts = [Q[calib[-1]]] if calib else [initial, Q[rp[-1]]]
        i = pick(scores, starts, [Q[ap[0]], Q[ap[-1]]] if k == 17 else ())
        calib.append(i)
        info += np.outer(features[i], features[i])

    def records(indices, names, trials):
        out = []
        for i, name in zip(indices, names):
            q, T, quality, clearance, vis, observation = pool[i]
            xy, delta, shift, margin = standing.metrics(q)
            _, _, heavy_shift, heavy_margin = heavy.metrics(q)
            solution = solve_ik(T, q + [.03, -.02, .01, .02, -.01, .01, .01],
                                model=arm, starts=2, secondary=False)
            out.append(dict(
                point_id=name, trials=trials, q_target_rad=q.tolist(),
                target_position_m=T[:3, 3].tolist(),
                target_quaternion_xyzw=Rotation.from_matrix(T[:3, :3]).as_quat().tolist(),
                wrist_rpy_joint_deg=np.rad2deg(q[4:]).tolist(),
                **quality, **observation,
                ground_height_m=float(T[2, 3] + height),
                com_ground_xy_m=xy.tolist(), com_shift_xy_mm=(delta * 1000).tolist(),
                com_shift_mm=shift * 1000, support_margin_mm=margin * 1000,
                com_shift_with_20pct_hand_mm=heavy_shift * 1000,
                support_margin_with_20pct_hand_mm=heavy_margin * 1000,
                clearance_mm=clearance * 1000, visible_markers_per_camera=vis.sum(axis=1).tolist(),
                camera_count_per_marker=vis.sum(axis=0).tolist(),
                ik_position_error_m=solution.position_error_m,
                ik_orientation_error_rad=solution.orientation_error_rad,
            ))
        return out

    K = P[calib]
    sv = np.linalg.svd(K - K.mean(axis=0), compute_uv=False)
    condition = float(sv[0] / sv[-1])
    if condition > MAX_CALIB_CONDITION:
        raise ValueError(f"Calibration position condition {condition:.2f} exceeds {MAX_CALIB_CONDITION}")
    rows = dict(
        rp=records(rp, "ABC", 20),
        calib=records(calib, [f"K{i:02d}" for i in range(1, 19)], 1),
        ap=records(ap, "DEF", 20),
    )
    allrows = sum(rows.values(), [])
    result = dict(
        schema_version=3, base_link="torso_link", tcp_link=arm.tcp_link, units="m,rad",
        selection_seed=seed, candidate_count=len(pool), attempts=attempts, initial_q_rad=initial.tolist(),
        workcell=dict(
            torso_bounds_m=[WORKCELL_MIN_M.tolist(), WORKCELL_MAX_M.tolist()],
            torso_height_m=height, bench_height_m=BENCH_HEIGHT_M, bench_xy_m=BENCH_XY_M.tolist(),
            mass_kg=standing.mass_kg, zero_com_xy_m=standing.zero_com[:2].tolist(),
            support_polygon_xy_m=standing.support_xy.tolist(),
            sole_contacts_torso_m=[f.tolist() for f in standing.feet],
            max_com_shift_mm=MAX_COM_SHIFT_M * 1000, min_support_margin_mm=MIN_SUPPORT_MARGIN_M * 1000,
            min_clearance_mm=MIN_POINT_CLEARANCE_M * 1000, min_limit_margin_deg=MIN_POINT_LIMIT_MARGIN_DEG,
            min_path_clearance_bound_mm=config["clearance_m"] * 1000,
            min_path_limit_margin_bound_deg=config["soft_margin_deg"],
        ),
        selection_criteria=dict(
            joint_bounds_deg={stage: waypoint_joint_bounds(stage).T.tolist() for stage in STAGES},
            back_of_hand_normal="-Y_tcp",
            min_back_of_hand_z=MIN_BACK_OF_HAND_Z, max_back_of_hand_y=MAX_BACK_OF_HAND_Y,
            max_camera_incidence_deg=MAX_CAMERA_INCIDENCE_DEG,
            min_camera_2d_sep_diameters=MIN_CAMERA_SEPARATION_DIAMETERS,
            camera_names=[c["name"] for c in optics[1]], visible_markers_per_camera=4,
            nominal_marker_diameter_mm=float(2 * geo.marker_radii[0] * 1000),
            hand_mass_check_scale=1.2, min_pair_distance_m=.038, min_rp_ap_candidate_distance_m=.061,
            candidate_ground_height_bands_m=[[a, b] for _, a, b, *_ in strata],
            candidate_band_min_jacobian_sigma=[threshold for _, _, _, threshold, *_ in strata],
            calibration_height_bands_m=calib_bands, calibration_points_per_band=6,
            max_calibration_position_condition_number=MAX_CALIB_CONDITION,
        ),
        geometry=dict(
            span_m=np.ptp(P[used], axis=0).tolist(), calibration_span_m=np.ptp(K, axis=0).tolist(),
            calibration_singular_values_m=sv.tolist(), calibration_condition_number=condition,
            wrist_angle_span_deg=np.rad2deg(np.ptp(Q[calib, 4:], axis=0)).tolist(),
            min_limit_margin_deg=min(x["limit_margin_deg"] for x in allrows),
            min_clearance_mm=min(x["clearance_mm"] for x in allrows),
            ground_height_range_m=[min(ground[used]), max(ground[used])],
            min_support_margin_mm=min(x["support_margin_mm"] for x in allrows),
            max_com_shift_mm=max(x["com_shift_mm"] for x in allrows),
            max_com_shift_with_20pct_hand_mm=max(x["com_shift_with_20pct_hand_mm"] for x in allrows),
            min_support_margin_with_20pct_hand_mm=min(x["support_margin_with_20pct_hand_mm"] for x in allrows),
            max_camera_incidence_deg=max(x["max_camera_incidence_deg"] for x in allrows),
            min_camera_2d_sep_diameters=min(x["min_camera_2d_sep_diameters"] for x in allrows),
            visible_point_ray_checks=sum(sum(x["visible_markers_per_camera"]) for x in allrows),
        ),
        **rows,
    )
    result["paths"] = dict(
        sim=preflight(result, config, hand_mass_scale=1.2, check_optics=True),
        continuous_order=preflight(result, real_config, reset_between_stages=False, hand_mass_scale=1.2,
                                   check_optics=True),
        single_stage_checks=preflight(result, real_config, repeats=1, hand_mass_scale=1.2, check_optics=True),
    )
    if any(path["max_rebound_after_tcp_within_50mm_mm"] > .001 for path in result["paths"].values()):
        raise ValueError("Planned TCP distance rebounds within 50 mm of the target")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidates", type=int, default=1400)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--out", type=Path, default=ROOT / "config/waypoints.json")
    a = p.parse_args()
    result = design(a.candidates, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(geometry=result["geometry"], paths=result["paths"]), indent=2), flush=True)


if __name__ == "__main__":
    main()
