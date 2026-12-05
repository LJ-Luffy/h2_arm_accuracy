#!/usr/bin/env python3
"""汇总已对齐的三阶段实机记录，核对官方结果与胸部位姿代理量。"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from h2_accuracy.calibration import fit_transform
from h2_accuracy.io_utils import _motive_columns, _window_span, read_events
from h2_accuracy.kinematics import fit_four_markers, read_offset
from h2_accuracy.repeatability import rp_statistics
from h2_control.diagnostics import load_telemetry
from h2_control.model import ArmKinematics, MODEL, TAU_MAX

STAGES = ("rp", "calib", "ap")


def read_capture(path, body):
    """Read only the rigid body and its four measured marker columns."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = []
        for row in reader:
            if any(row):
                header.append(row)
            if row and row[0].strip().lower() == "frame":
                break
        pos, quat, scale, period, body = _motive_columns(header, body)
        kinds = next(i for i, row in enumerate(header) if "Rigid Body" in row)
        types, names, ids = header[kinds:kinds + 3]
        groups, axes = header[-2:]

        def field(kind, name, group, axis=None):
            matches = [i for i in range(2, len(axes)) if (types[i], names[i], groups[i]) == (kind, name, group)
                       and (axis is None or axes[i] == axis)]
            if len(matches) != 1:
                raise ValueError(f"{path}: 缺少或重复 Motive 列 {name} {group} {axis or ''}")
            return matches[0]

        observed = [field("Marker", f"{body}:Marker{i}", "Position", axis)
                    for i in range(1, 5) for axis in "XYZ"]
        err = field("Rigid Body", body, "Error Per Marker")
        columns = [0, 1, *pos, *quat, err, *observed]
        values = np.fromiter((float(row[i]) if i < len(row) and row[i] else np.nan
                             for row in reader if any(row) for i in columns), dtype=float).reshape(-1, len(columns))
    frames = values[:, 0].astype(int)
    time = values[:, 1]
    p, q = values[:, 2:5] * scale, values[:, 5:9]
    valid = np.isfinite(p).all(axis=1) & np.isfinite(q).all(axis=1) & (np.linalg.norm(q, axis=1) > 1e-8)
    return dict(frames=frames, time=time, position=p, quaternion=q, valid=valid, period_s=period,
                rigid_body_id=ids[pos[0]], error_per_marker_mm=values[:, 9] * scale * 1000,
                markers=values[:, 10:].reshape(-1, 4, 3) * scale)


def table(path, id_fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [{k: v if k in id_fields else float(v) if v else None for k, v in row.items()}
                for row in csv.DictReader(handle)]


def window(stamps, event, settle, span):
    return np.arange(*_window_span(stamps, event.time + settle, event.time + settle + span).indices(len(stamps)))


def interval_stats(interval_ms):
    return dict(n=len(interval_ms), median_ms=np.median(interval_ms), p95_ms=np.percentile(interval_ms, 95),
                max_ms=interval_ms.max(), effective_hz=1000 / np.mean(interval_ms),
                over_15ms=int(np.sum(interval_ms > 15)), over_20ms=int(np.sum(interval_ms > 20)))


def stage_measurements(stage, raw, processed, results, offset, arm, cad_center):
    cfg = json.loads((raw / "real_run.json").read_text())
    if cfg.get("arm_model_sha256") != sha256(MODEL.read_bytes()).hexdigest():
        raise ValueError(f"{stage}: 实机采集使用了其他运动学模型")
    settle, span = cfg["settle_s"], cfg["window_s"]
    all_events = read_events(raw / "events.csv")
    events = [event for event in all_events if event.trial > 0]
    labels, phase, jt, axes = load_telemetry(raw / "telemetry.csv")
    joints = np.loadtxt(raw / "joints.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(joints[:, 0], jt)
    np.testing.assert_array_equal(joints[:, 1:], axes["q"])
    meta = yaml.safe_load((results / "run_metadata.yaml").read_text())
    if (meta["settle_s"], meta["window_s"]) != (settle, span):
        raise ValueError(f"{stage}: 官方输出取窗与采集配置不同")
    capture = read_capture(processed / "mocap_aligned.csv", meta["rigid_body"])
    inverse = np.linalg.inv(offset)
    official_fk = {(r["point_id"], int(r["trial"])): r for r in table(raw / "fk_errors.csv", {"point_id", "stage"})}
    local_balls, visits, check = [], [], []
    for event in events:
        stamp = capture["time"]
        mc = window(stamp, event, settle, span)
        mc = mc[capture["valid"][mc]]
        tf = window(jt, event, 0., settle + span + 1e-5)
        frames = np.array([i for i in tf if phase[i] == "window" and labels[i] == (stage, event.point_id, event.trial)])
        if len(frames) < .9 * cfg["control_hz"] * span:
            raise ValueError(f"{stage}/{event.point_id}/{event.trial}: 关节采样窗缺失")
        q = axes["q"][frames]
        q_target = axes["q_des"][frames[0]]
        fk = np.array([arm.fk(angles) for angles in q])
        # Calibration uses the numeric joint window. Online FK uses the recorded phase.
        registration_frames = window(jt, event, settle, span)
        registration_fk = fk if np.array_equal(frames, registration_frames) else np.array(
            [arm.fk(angles) for angles in axes["q"][registration_frames]])
        target = arm.fk(q_target)
        rb_rotation = Rotation.from_quat(capture["quaternion"][mc]).as_matrix()
        rb_pos = capture["position"][mc]
        centers = capture["markers"][mc]
        visible = np.isfinite(centers).all(axis=(1, 2))
        centroid = centers[visible].mean(axis=1)
        local_balls.append(np.einsum("nji,nmj->nmi", rb_rotation[visible], (centers - rb_pos[:, None])[visible]))
        tip = rb_pos + rb_rotation @ inverse[:3, 3]
        fk_pos = fk[:, :3, 3].mean(axis=0)
        tracking = np.linalg.norm(fk[:, :3, 3] - target[:3, 3], axis=1) * 1000
        key = (event.point_id, event.trial)
        expected = official_fk[key]
        np.testing.assert_allclose(tracking.mean(), expected["fk_position_error_mm"], atol=1e-8)
        joint_interp = np.column_stack([np.interp(stamp[mc], jt, axis) for axis in axes["q"].T])
        f_interp = np.array([arm.fk(angles) for angles in joint_interp])
        proxy_r = (rb_rotation @ inverse[:3, :3]) @ f_interp[:, :3, :3].transpose(0, 2, 1)
        proxy_t = tip - np.einsum("nij,nj->ni", proxy_r, f_interp[:, :3, 3])
        check.append(float(expected["n_frames"]) - len(frames))
        visits.append(dict(point_id=event.point_id, trial=event.trial, event_s=event.time, frames=len(mc),
                           world_rb=rb_pos.mean(axis=0), world_tcp=tip.mean(axis=0), target_tcp=target[:3, 3],
                           world_rb_rotation=Rotation.from_matrix(rb_rotation).mean().as_matrix(),
                           fk_tcp=fk_pos, fk_tcp_synced=f_interp[:, :3, 3].mean(axis=0),
                           fk_rb=(registration_fk[:, :3, 3] +
                                  registration_fk[:, :3, :3] @ offset[:3, 3]).mean(axis=0),
                           world_marker_centroid=centroid.mean(axis=0),
                           fk_marker_centroid=(registration_fk[:, :3, 3] +
                                               registration_fk[:, :3, :3] @ cad_center).mean(axis=0),
                           pivot_to_centroid_p95_mm=1000*np.percentile(
                               np.linalg.norm(centroid-rb_pos[visible], axis=1), 95),
                           fk_tracking_mean_mm=tracking.mean(), fk_tracking_peak_mm=tracking.max(),
                           proxy_world_rotation=Rotation.from_matrix(proxy_r).mean().as_matrix(),
                           proxy_world_translation=proxy_t.mean(axis=0),
                           marker_error_p95_mm=np.nanpercentile(capture["error_per_marker_mm"][mc], 95)))
    np.testing.assert_array_equal(check, 0.)
    formal = np.array([s == stage and trial > 0 for s, _, trial in labels])
    max_torque = np.max(np.abs(axes["tau_est"]), axis=0)
    delta = np.diff(jt) * 1000
    timing = json.loads((results / "time_alignment.json").read_text())
    stats = dict(events=len(all_events), visits=len(events),
                 first_event_s=all_events[0].time, first_formal_s=events[0].time, last_event_s=events[-1].time,
                 log_start_s=jt[0], log_end_s=jt[-1], profile=cfg["profile"], control_hz=cfg["control_hz"],
                 settle_s=settle, window_s=span, velocity_rad_s=cfg["velocity_rad_s"],
                 kp=cfg["kp"], kd=cfg["kd"], ki=cfg["ki"],
                 mocap=dict(frames=len(capture["frames"]), valid=int(capture["valid"].sum()),
                            no_pose_frame_ids=capture["frames"][~capture["valid"]],
                            frame_index_gaps=int(np.sum(np.diff(capture["frames"]) != 1)),
                            rigid_body=meta["rigid_body"], rigid_body_id=capture["rigid_body_id"],
                            frame_rate_hz=1 / capture["period_s"],
                            duration_s=np.ptp(capture["time"]) / timing["scale"],
                            stable_frames=min(v["frames"] for v in visits),
                            stable_frames_max=max(v["frames"] for v in visits)),
                 clock=timing, control=interval_stats(delta),
                 max_torque_nm=max_torque, max_torque_percent=max_torque/TAU_MAX*100,
                 formal_peak_torque_nm=np.max(abs(axes["tau_est"][formal]), axis=0))
    return stats, visits, np.concatenate(local_balls), delta


def summarize_markers(stage_balls, source, offset):
    """Check measured geometry against the RP offset, within the common body ID."""
    spec = yaml.safe_load(source.read_text())["markers"]
    names = tuple(spec)
    nominal = np.array([spec[k]["cad_m"] for k in names])
    rp_local = np.array([spec[k]["rb_m"] for k in names])
    # Recover the export order from the RP aggregate; no per-stage manual relabelling.
    rp_medians = np.median(stage_balls["rp"], axis=0)
    indices = min(permutations(range(4)), key=lambda i: np.linalg.norm(rp_medians[list(i)] - rp_local))
    order = tuple(f"Marker{i+1}" for i in indices)
    np.testing.assert_allclose(rp_local, rp_medians[list(indices)], atol=1e-6, rtol=0)
    summary = {}
    for stage, ball in stage_balls.items():
        local = np.median(ball[:, list(indices)], axis=0)
        now = {name: dict(cad_m=c, rb_m=b) for name, c, b in zip(names, nominal, local)}
        _, fit = fit_four_markers(now)
        pivot = fit_transform(local, rp_local)
        pairs = list(combinations(range(4), 2))
        fixed_residual = np.linalg.norm(local@offset[:3, :3].T+offset[:3, 3]-nominal, axis=1)*1000
        summary[stage] = dict(stable_all_four=len(ball), marker_to_cad=dict(zip(order, names)),
                             median_local_mm=1000*local, max_local_delta_from_rp_mm=1000*np.max(np.linalg.norm(local-rp_local, axis=1)),
                             local_delta_by_cad_mm=dict(zip(names, 1000*np.linalg.norm(local-rp_local, axis=1))),
                             shape_pair_delta_from_rp_mm={f"{names[i]}–{names[j]}": float(1000*(
                                 np.linalg.norm(local[i]-local[j])-np.linalg.norm(rp_local[i]-rp_local[j]))) for i,j in pairs},
                             fixed_offset_residuals_mm=dict(zip(names,fixed_residual)),
                             fixed_offset_rms_mm=np.sqrt(np.mean(fixed_residual**2)),
                             reestimated_fit_rms_mm=1000*fit["rms_m"],
                             reestimated_max_pair_error_mm=1000*fit["pair_distance_max_error_m"],
                             reestimated_fit_warnings=fit["warnings"],
                             local_frame_shift_mm=1000*np.linalg.norm(pivot[:3, 3]),
                             local_frame_angle_deg=np.rad2deg(Rotation.from_matrix(pivot[:3, :3]).magnitude()))
    return summary


def group(visits, key, points):
    return np.array([[v[key] for v in visits if v["point_id"] == point] for point in points])


def point_centered(a):
    return a-a.mean(axis=1, keepdims=True)


def rp_results(visits, official):
    points = ("A", "B", "C")
    p = {kind: group(visits, kind, points) for kind in ("world_rb", "world_tcp", "fk_tcp")}
    rot = group(visits, "world_rb_rotation", points)
    deviations = point_centered(p["world_rb"]) * 1000
    mean_round = deviations.mean(axis=0)
    common = len(points)*np.sum(mean_round**2)/np.sum(deviations**2)
    tcp = point_centered(p["world_tcp"]) * 1000
    global_r = Rotation.from_matrix(np.array([v["proxy_world_rotation"] for v in visits])).mean().as_matrix()
    fk = point_centered(group(visits, "fk_tcp_synced", points) @ global_r.T)*1000
    energy = {name: float(np.mean(np.sum(x*x, axis=2))) for name,x in
              (("world_tcp",tcp),("rotated_fk",fk),("world_minus_fk",tcp-fk))}
    xyz_correlation = {f"{points[i]}–{points[j]}": [np.corrcoef(deviations[i,:,a],deviations[j,:,a])[0,1]
                                                   for a in range(3)] for i,j in combinations(range(3),2)}
    points_summary = []
    for i, o in enumerate(official):
        np.testing.assert_allclose(rp_statistics(p["world_rb"][i])["rp_mm"], o["rp_mm"], atol=1e-8)
        orientations = Rotation.from_matrix(rot[i])
        alpha = np.rad2deg((orientations.mean().inv()*orientations).magnitude())
        eig, basis = np.linalg.eigh(np.cov(deviations[i].T))
        axis = basis[:,-1] * np.sign(basis[np.argmax(abs(basis[:,-1])),-1])
        points_summary.append(dict(**o, tcp_rp_mm=rp_statistics(p["world_tcp"][i])["rp_mm"],
                                   fk_rp_mm=rp_statistics(p["fk_tcp"][i])["rp_mm"],
                                   rotation_deviation_mean_deg=np.mean(alpha), rotation_deviation_sd_deg=alpha.std(ddof=1),
                                   rotation_deviation_max_deg=alpha.max(), rotation_mean_plus_3sd_deg=alpha.mean()+3*alpha.std(ddof=1),
                                   first_pc_axis_xyz=axis, first_pc_fraction=eig[-1]/eig.sum(),
                                   rp_after_round_mean_mm=rp_statistics((deviations[i]-mean_round)/1000)["rp_mm"],
                                   rp_after_other_points_mean_mm=rp_statistics(1.5*(deviations[i]-mean_round)/1000)["rp_mm"]))
    return dict(points=points_summary, energy_mm2=energy, encoder_energy_ratio=energy["rotated_fk"]/energy["world_tcp"],
                same_round_projection_share=common, same_round_cross_covariance_share=(3*common-1)/2,
                other_points_mean_variance_change=2.25*(1-common)-1, correlation_xyz=xyz_correlation,
                torso_proxy_world_rotation=global_r)


def apply(matrix, p):
    return p@matrix[:3,:3].T+matrix[:3,3]


def calibration_results(visits, fit):
    wt = np.asarray(fit["T_world_torso"])
    tw = np.asarray(fit["T_torso_world"])
    rows = []
    for visit, row in zip(visits, fit["residuals"], strict=True):
        if visit["point_id"] != row["point_id"]:
            raise ValueError("标定点顺序与拟合输出不同")
        measured = apply(tw, visit["world_rb"])
        predicted = visit["fk_rb"]
        np.testing.assert_allclose(np.linalg.norm(measured-predicted)*1000,row["error_mm"],atol=1e-6)
        rows.append(dict(**row, measured_torso_rb_m=measured, predicted_torso_rb_m=predicted,
                         marker_error_p95_mm=visit["marker_error_p95_mm"]))
    loo = np.array([row["loocv_error_mm"] for row in rows])
    loo_limit = np.median(loo)+3*1.4826*np.median(abs(loo-np.median(loo)))
    # A four-sphere centroid is independent of the reported rigid-body attitude and labels.
    centers_in_torso = np.array([v["fk_marker_centroid"] for v in visits])
    centers_in_world = np.array([v["world_marker_centroid"] for v in visits])
    fitted_centers = apply(fit_transform(centers_in_torso, centers_in_world), centers_in_torso)
    centroid_rmse = 1000 * np.sqrt(np.mean(np.sum((fitted_centers-centers_in_world)**2, axis=1)))
    large_angle = [r for r in rows if r["angle_deg"] > 150]
    return dict(rmse_mm=fit["rmse_mm"], loocv_rmse_mm=fit["loocv_rmse_mm"], orientation_weight_m_per_rad=fit["orientation_weight_m_per_rad"],
                max_error_mm=fit["max_error_mm"], max_point=max(rows,key=lambda r:r["error_mm"])["point_id"],
                loocv_max_error_mm=fit["loocv_max_error_mm"], loocv_max_point=max(rows,key=lambda r:r["loocv_error_mm"])["point_id"],
                loocv_mad_threshold_mm=loo_limit, loocv_mad_flagged_points=[r["point_id"] for r in rows if r["loocv_error_mm"]>loo_limit],
                large_attitude_discrepancy_points=[r["point_id"] for r in large_angle],
                large_attitude_discrepancy_range_deg=[min(r["angle_deg"] for r in large_angle),
                                                       max(r["angle_deg"] for r in large_angle)] if large_angle else [],
                marker_centroid_fit_rmse_mm=centroid_rmse,
                max_window_p95_pivot_to_centroid_mm=max(v["pivot_to_centroid_p95_mm"] for v in visits),
                T_world_torso=wt, T_torso_world=tw, quat_xyzw=Rotation.from_matrix(wt[:3,:3]).as_quat(),
                euler_world_xyz_deg=Rotation.from_matrix(wt[:3,:3]).as_euler("xyz",degrees=True),
                world_axes_of_torso=wt[:3,:3], rows=rows)


def ap_results(visits, official, rows, distances, tw):
    points = ("D","E","F")
    optical = apply(tw, group(visits,"world_tcp",points))
    target = group(visits,"target_tcp",points)
    fk = group(visits,"fk_tcp",points)
    ordered = sorted(rows,key=lambda r:(r["point_id"],r["trial"]))
    eager = np.array([[r[f"tcp_torso_{a}_m"] for a in "xyz"] for r in ordered]).reshape(optical.shape)
    np.testing.assert_allclose(eager,optical,atol=1e-8)
    fit = fit_transform(optical.reshape(-1,3),fk.reshape(-1,3))
    goal_fit = fit_transform(optical.reshape(-1,3),target.reshape(-1,3))
    corrected = apply(fit,optical)
    ap_wt = np.linalg.inv(fit@tw)
    calib_wt = np.linalg.inv(tw)
    rot = Rotation.from_matrix(ap_wt[:3,:3]@calib_wt[:3,:3].T)
    delta = ap_wt[:3,3]-calib_wt[:3,3]
    cv = np.empty_like(optical)
    for i in range(optical.shape[1]):
        keep = np.arange(optical.shape[1])!=i
        cv[:,i] = apply(fit_transform(optical[:,keep].reshape(-1,3),fk[:,keep].reshape(-1,3)),optical[:,i])
    halves = {}
    for name, train, test in (("fit_first_10",slice(0,10),slice(10,None)),
                              ("fit_last_10",slice(10,None),slice(0,10))):
        model = fit_transform(optical[:,train].reshape(-1,3),fk[:,train].reshape(-1,3))
        predict = apply(model,optical[:,test])
        halves[name] = dict(transform=model, other_half_ap_mm=1000*np.linalg.norm(
            predict.mean(axis=1)-target[:,test].mean(axis=1),axis=1))
    for row in distances:
        i,k=points.index(row["point_a"]),points.index(row["point_b"])
        updated=1000*np.linalg.norm(corrected[i].mean(axis=0)-corrected[k].mean(axis=0))
        np.testing.assert_allclose(updated,row["measured_mm"],atol=1e-8)
        row["after_rigid_correction_mm"]=updated
        row["fk_distance_mm"]=1000*np.linalg.norm(fk[i].mean(axis=0)-fk[k].mean(axis=0))
        row["fk_ad_mm"]=row["fk_distance_mm"]-row["target_mm"]
        row["external_minus_fk_distance_mm"]=row["measured_mm"]-row["fk_distance_mm"]
    summary=[]
    for i, row in enumerate(official):
        origin = optical[i].mean(axis=0)
        goal = target[i].mean(axis=0)
        np.testing.assert_allclose(1000*np.linalg.norm(origin-goal),row["ap_mm"],atol=1e-8)
        angles = [r["angle_deg"] for r in ordered if r["point_id"]==points[i]]
        track = [v["fk_tracking_mean_mm"] for v in visits if v["point_id"]==points[i]]
        summary.append(dict(**row, fk_tracking_mean_mm=np.mean(track), fk_tracking_visit_max_mm=max(track),
                            fk_rp_mm=rp_statistics(fk[i])["rp_mm"], angle_mean_deg=np.mean(angles), angle_max_deg=max(angles),
                            residual_ap_after_fk_fit_mm=1000*np.linalg.norm(corrected[i].mean(axis=0)-goal),
                            residual_ap_after_target_fit_mm=1000*np.linalg.norm(apply(goal_fit,origin)-goal),
                            cross_validated_ap_mm=1000*np.linalg.norm(cv[i].mean(axis=0)-goal)))
    return dict(points=summary,visits=ordered,distances=distances,stance_adjustment=dict(
        torso_frame_alignment=fit, T_world_torso_ap_proxy=ap_wt, used="60 AP measurements paired with measured-joint FK",
        translation_delta_world_mm=delta*1000, translation_delta_norm_mm=1000*np.linalg.norm(delta),
        translation_delta_calib_torso_mm=calib_wt[:3,:3].T@delta*1000,
        rotation_magnitude_deg=np.rad2deg(rot.magnitude()), rotation_vec_world_deg=np.rad2deg(rot.as_rotvec()),
        tilt_of_up_deg=np.rad2deg(np.arccos(np.clip(calib_wt[:3,2]@ap_wt[:3,2],-1,1))),
        before_fk_rmse_mm=1000*np.sqrt(np.mean(np.sum((optical-fk)**2,axis=2))),
        after_fk_rmse_mm=1000*np.sqrt(np.mean(np.sum((corrected-fk)**2,axis=2))),
        held_out_round_fk_rmse_mm=1000*np.sqrt(np.mean(np.sum((cv-fk)**2,axis=2))),
        after_fk_center_rmse_mm=1000*np.sqrt(np.mean(np.sum((corrected.mean(axis=1)-fk.mean(axis=1))**2,axis=1))),
        half_split=halves))


def json_value(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(type(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"data/results/real_20261205")
    parser.add_argument("--raw", type=Path, default=ROOT/"data/raw")
    parser.add_argument("--processed", type=Path, default=ROOT/"data/processed")
    args = parser.parse_args()
    out, raw, processed = args.results, args.raw, args.processed
    link, offset = read_offset(raw/"offset.yaml")
    arm = ArmKinematics(tcp_link=link)
    marker_source = raw/"motive_marker_fit.yaml"
    marker_pairs = yaml.safe_load(marker_source.read_text())["markers"]
    cad_center = np.mean([m["cad_m"] for m in marker_pairs.values()], axis=0)
    stage_stats, visits, balls, intervals = {}, {}, {}, []
    for stage in STAGES:
        stats, rows, local_balls, dt = stage_measurements(stage, raw/stage, processed/stage, out/stage, offset, arm, cad_center)
        stage_stats[stage], visits[stage], balls[stage] = stats, rows, local_balls
        intervals.append(dt)
    if len({s["mocap"]["rigid_body_id"] for s in stage_stats.values()})!=1:
        raise ValueError("三阶段 Motive 刚体 ID 不同")
    calib = calibration_results(visits["calib"],yaml.safe_load((out/"calib/world_to_torso_calib.yaml").read_text()))
    ap = ap_results(visits["ap"],table(out/"ap/ap_summary.csv",{"point_id"}),
                    table(out/"ap/ap_visits.csv",{"point_id"}),table(out/"ap/ap_distances.csv",{"point_a","point_b"}),
                    calib["T_torso_world"])
    rp = rp_results(visits["rp"],table(out/"rp/rp_summary.csv",{"point_id"}))
    first = stage_stats["ap"]
    last = stage_stats["calib"]
    totals = dict(formal_visits=sum(s["visits"] for s in stage_stats.values()),
                  control=interval_stats(np.concatenate(intervals)),
                  valid_mocap_frames=sum(s["mocap"]["valid"] for s in stage_stats.values()),
                  total_mocap_frames=sum(s["mocap"]["frames"] for s in stage_stats.values()),
                  max_torque_nm=np.max([s["max_torque_nm"] for s in stage_stats.values()],axis=0),
                  formal_peak_torque_nm=np.max([s["formal_peak_torque_nm"] for s in stage_stats.values()],axis=0),
                  calib_ap_log_start_gap_s=first["log_start_s"]-last["log_start_s"],
                  calib_ap_first_formal_gap_s=first["first_formal_s"]-last["first_formal_s"],
                  calib_last_to_ap_initial_s=first["first_event_s"]-last["last_event_s"],
                  calib_last_to_ap_first_formal_s=first["first_formal_s"]-last["last_event_s"])
    totals["max_torque_percent"] = totals["max_torque_nm"]/TAU_MAX*100
    totals["formal_peak_torque_percent"] = totals["formal_peak_torque_nm"]/TAU_MAX*100
    fit = yaml.safe_load((raw/"offset.yaml").read_text())
    report = dict(totals=totals, stages=stage_stats, offset=fit, rp=rp, calibration=calib,
                  ap=ap, markers=summarize_markers(balls,marker_source,offset))
    path = out/"full_summary.json"
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=json_value,allow_nan=False)+"\n",encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
