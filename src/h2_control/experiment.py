"""Common schedule and validation; MuJoCo imported only by SimulationBackend."""

import csv
import json
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from h2_accuracy.kinematics import read_offset
from .model import ArmKinematics, ROOT, TAU_MAX
from .geometry import SafetyGeometry, load_optics
from .controller import PrecisionController, load_config
from .trajectory import plan_approach
from .standing import MAX_COM_SHIFT_M, MIN_SUPPORT_MARGIN_M, WORKCELL_MIN_M, WORKCELL_MAX_M, StandingGeometry

STAGES = ("rp", "calib", "ap")


def read_waypoints(path=None):
    data = json.loads(Path(path or ROOT / "config/waypoints.json").read_text())
    if data.get("base_link", data.get("target_frame", "torso_link")) != "torso_link":
        raise ValueError("Waypoint base must be torso_link")
    arm = ArmKinematics(tcp_link=data["tcp_link"])
    geo = SafetyGeometry(arm)
    ids = set()
    allp = []
    for stage, count in [("rp", 3), ("calib", 18), ("ap", 3)]:
        if len(data[stage]) != count:
            raise ValueError(f"{stage}: wrong count")
        for row in data[stage]:
            if row["point_id"] in ids:
                raise ValueError("Duplicate point id")
            ids.add(row["point_id"])
            q = np.asarray(row["q_target_rad"])
            T = arm.fk(q)
            if arm.limit_margin_deg(q) < 15 - 1e-8:
                raise ValueError("Waypoint soft limit")
            if geo.clearance(q) < 0.015:
                raise ValueError("Waypoint collision")
            if data.get("workcell"):
                p = T[:3, 3]
                if np.any(p < WORKCELL_MIN_M) or np.any(p > WORKCELL_MAX_M):
                    raise ValueError("Waypoint outside chemistry workcell")
                _, _, shift, support = geo.standing.metrics(q)
                if shift >= MAX_COM_SHIFT_M or support < MIN_SUPPORT_MARGIN_M:
                    raise ValueError("Waypoint whole-body CoM outside standing bounds")
            if np.linalg.norm(T[:3, 3] - row["target_position_m"]) > 1e-6:
                raise ValueError("Waypoint FK position mismatch")
            R = Rotation.from_quat(row["target_quaternion_xyzw"]).as_matrix()
            if Rotation.from_matrix(R @ T[:3, :3].T).magnitude() > 1e-6:
                raise ValueError("Waypoint FK rotation mismatch")
            if stage == "ap" and min(np.linalg.norm(T[:3, 3] - p) for p in allp) < 0.02:
                raise ValueError("AP must be independent")
            allp.append(T[:3, 3])
    return data


def schedule(points, stage, repeats=20, *, include_initial=True):
    if stage == "calib":
        return [(p, 1) for p in points]
    initial = [(points[0], 0)] if include_initial else []
    return initial + [
        (p, trial) for trial in range(1, repeats + 1) for p in points
    ]


def near_target_rebound_m(distances):
    """Largest departure after first coming within 5 mm on a distinct visit."""
    errors = np.asarray(distances)
    if errors[0] <= .010:  # A repeat visit intentionally starts at the same target.
        return 0.
    closest = np.minimum.accumulate(errors)
    return float(np.max(np.where(closest < .005, errors - closest, 0.)))


def path_metrics(trajectory, model, geo, margin_deg=15.0, clearance=0.015, standing=None, *,
                 optics=None, sample_step_rad=.008):
    standing = standing or geo.standing
    min_gap = swept_gap = min_limit = min_support = np.inf
    max_shift = max_interval = 0.
    ray_checks = 0
    max_v, max_a = np.zeros(7), np.zeros(7)
    target = model.fk(trajectory.segments[-1].end)[:3, 3]
    tcp_errors = []
    for seg in trajectory.segments:
        travel_rate = seg.speed_bound.sum()
        intervals = max(2, int(np.ceil(travel_rate * seg.duration / sample_step_rad)))
        interval = travel_rate * seg.duration / intervals
        max_interval = max(max_interval, interval)
        for t in np.linspace(0, seg.duration, intervals + 1):
            q, v, a = seg.sample(t)
            max_v, max_a = np.maximum(max_v, abs(v)), np.maximum(max_a, abs(a))
            frames = model.frames(q)[0]
            tcp_errors.append(np.linalg.norm(frames[-1, :3, 3] - target))
            min_limit = min(min_limit, model.limit_margin_deg(q))
            gap, bound = geo.swept_clearance(q, frames, interval * .5)
            min_gap, swept_gap = min(min_gap, gap), min(swept_gap, bound)
            _, _, shift, support = standing.metrics(q, frames)
            max_shift = max(max_shift, shift)
            min_support = min(min_support, support)
            if optics is not None:
                visible = geo.camera_visibility(q, *optics, frames=frames)
                if not visible.all():
                    raise ValueError(f"Path camera occlusion: {visible.sum()}/{visible.size} at {t:.3f} s in segment")
                ray_checks += visible.size
    # One half interval from the nearest sampled pose. Bound displacement of
    # all moving mass by its farthest radius from any upstream joint.
    com_guard = max_interval * .5 * geo.motion_radius_m * standing.moving_mass.sum() / standing.mass_kg
    limit_bound = min_limit - np.rad2deg(max_interval * .5)
    if limit_bound < margin_deg - 1e-8:
        raise ValueError(f"Path violates soft limit: {min_limit:.2f}°")
    if swept_gap < clearance:
        raise ValueError(f"Path clearance insufficient: sampled {min_gap * 1000:.1f} mm, bound {swept_gap * 1000:.1f} mm")
    if max_shift + com_guard >= MAX_COM_SHIFT_M or min_support - com_guard < MIN_SUPPORT_MARGIN_M:
        raise ValueError(f"Path violates standing CoM bounds: shift {max_shift * 1000:.2f} mm, "
                         f"support {min_support * 1000:.2f} mm")
    return dict(
        clearance_m=min_gap, clearance_bound_m=swept_gap, limit_margin_deg=min_limit,
        limit_margin_bound_deg=limit_bound, visible_ray_checks=ray_checks,
        max_com_shift_m=max_shift, max_com_shift_bound_m=max_shift + com_guard,
        min_support_margin_m=min_support, min_support_margin_bound_m=min_support - com_guard,
        max_velocity_rad_s=max_v, max_acceleration_rad_s2=max_a,
        near_target_rebound_m=near_target_rebound_m(tcp_errors),
    )


def validate_path(trajectory, model, geo, margin_deg=15.0, clearance=0.015):
    return path_metrics(trajectory, model, geo, margin_deg, clearance)["clearance_m"]


def planned_path(start, target, cfg, model, consistent=True, validate=False, geo=None):
    path = plan_approach(start, target, cfg, model, consistent)
    if validate:
        validate_path(
            path,
            model,
            geo or SafetyGeometry(model),
            cfg["soft_margin_deg"],
            cfg["clearance_m"],
        )
    return path


def preflight(data, cfg, consistent=True, *, reset_between_stages=True, hand_mass_scale=1.,
              stages=STAGES, repeats=20, include_initial=True, check_optics=False):
    arm = ArmKinematics(tcp_link=data["tcp_link"])
    geo = SafetyGeometry(arm)
    standing = geo.standing if hand_mass_scale == 1 else StandingGeometry(arm, hand_mass_scale)
    optics = load_optics() if check_optics else None
    duration = 0.0
    cache = {}
    start = np.array(data["initial_q_rad"])
    for stage in stages:
        if reset_between_stages:
            start = np.array(data["initial_q_rad"])
        for row, _ in schedule(data[stage], stage, repeats, include_initial=include_initial):
            target = np.array(row["q_target_rad"])
            key = (tuple(start), tuple(target))
            if key not in cache:
                path = planned_path(start, target, cfg, arm, consistent)
                metrics = path_metrics(
                    path, arm, geo, cfg["soft_margin_deg"], cfg["clearance_m"], standing,
                    optics=optics,
                )
                cache[key] = (path.duration, metrics)
            duration += cache[key][0] + 3.5
            start = target
    checks = [metrics for _, metrics in cache.values()]
    return dict(
        unique_paths=len(cache),
        minimum_path_clearance_mm=min(m["clearance_m"] for m in checks) * 1000,
        minimum_path_clearance_bound_mm=min(m["clearance_bound_m"] for m in checks) * 1000,
        minimum_path_limit_margin_deg=min(m["limit_margin_deg"] for m in checks),
        minimum_path_limit_margin_bound_deg=min(m["limit_margin_bound_deg"] for m in checks),
        visible_path_ray_checks=int(sum(m["visible_ray_checks"] for m in checks)),
        maximum_path_com_shift_mm=max(m["max_com_shift_m"] for m in checks) * 1000,
        maximum_path_com_shift_bound_mm=max(m["max_com_shift_bound_m"] for m in checks) * 1000,
        minimum_path_support_margin_mm=min(m["min_support_margin_m"] for m in checks) * 1000,
        minimum_path_support_margin_bound_mm=min(m["min_support_margin_bound_m"] for m in checks) * 1000,
        peak_command_velocity_rad_s=np.max([m["max_velocity_rad_s"] for m in checks], axis=0).tolist(),
        peak_command_acceleration_rad_s2=np.max([m["max_acceleration_rad_s2"] for m in checks], axis=0).tolist(),
        max_rebound_after_tcp_within_5mm_mm=max(m["near_target_rebound_m"] for m in checks) * 1000,
        estimated_duration_s=duration,
    )


class SimulationBackend:
    def __init__(self, config=None):
        from h2_sim.runtime import ArmSimulation

        self.plant = ArmSimulation(config=config, profile="perturbed")
        self.dt = self.plant.model.opt.timestep

    def reset(self, q):
        self.plant.reset(q)

    def observe(self):
        return self.plant.observe()

    def step(self, command=None):
        from h2_sim.runtime import ArmSDKCommand

        return self.plant.step(
            None if command is None else ArmSDKCommand(*command.as_tuple())
        )

    @property
    def time(self):
        return self.plant.data.time

    @property
    def truth(self):
        return self.plant.data.qpos[self.plant.qids].copy()


def writer(stack, path, columns):
    stream = stack.enter_context(Path(path).open("w", newline="", encoding="utf-8"))
    w = csv.writer(stream)
    w.writerow(columns.split(","))
    return w


def settling_time(times, errors, band_mm):
    """Last exit from an absolute position band as sampled at the mocap rate."""
    outside = np.flatnonzero(errors > band_mm)
    if not len(outside):
        return 0.
    if outside[-1] == len(errors) - 1:
        return None
    return float(times[outside[-1] + 1])


def run_simulation(
    out=None,
    mode="adaptive_precision",
    *,
    controller_config=None,
    physics=None,
    waypoints=None,
    consistent=True,
    repeats=20,
    stages=STAGES,
    include_initial=True,
    check_paths=False,
    progress=True,
):
    recording = out is not None
    data = read_waypoints(waypoints)
    cfg = load_config() if controller_config is None else controller_config
    if cfg["tcp_link"] != data["tcp_link"]:
        raise ValueError("Controller / waypoint TCP mismatch")
    arm = ArmKinematics(tcp_link=data["tcp_link"])
    backend = SimulationBackend(physics)
    plant = backend.plant
    c = plant.config
    if check_paths:
        geo = SafetyGeometry(arm)
    if check_paths or recording:
        standing = StandingGeometry(arm, hand_mass_scale=c["hand_mass_scale"])
    period = 1 / cfg["control_hz"]
    control_ticks = int(round(period / backend.dt))
    sample_ticks = int(round(1 / c["mocap_hz"] / backend.dt))
    if (
        abs(control_ticks * backend.dt - period) > 1e-9
        or abs(sample_ticks * backend.dt - 1 / c["mocap_hz"]) > 1e-9
    ):
        raise ValueError("Rates must divide physics clock")
    if recording:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        offset_path = ROOT / "config/mount_and_markers.yaml"
        _, offset = read_offset(offset_path)
        world = np.eye(4)
        world[:3, :3] = Rotation.from_euler("xyz", [2, -3, 17], degrees=True).as_matrix()
        world[:3, 3] = [1.2, -0.4, 1.0]
        (out / "offset.yaml").write_text(offset_path.read_text())
        (out / "waypoints.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    trace = []
    trace_reference = None
    visit_metrics = []
    global_peak = np.zeros(7)
    paths = {}
    started = time.perf_counter()
    for stage in stages:
        backend.reset(data["initial_q_rad"])
        controller = PrecisionController(mode, cfg, arm)
        visits = schedule(data[stage], stage, repeats, include_initial=include_initial)
        visit_count = sum(trial > 0 for _, trial in visits)
        completed = 0
        tick = 0
        start = np.array(data["initial_q_rad"])
        with ExitStack() as stack:
            if recording:
                folder = out / stage
                folder.mkdir(exist_ok=True)
                mocap = writer(stack, folder / "mocap.csv", "time_s,x_m,y_m,z_m,qx,qy,qz,qw")
                joints = writer(stack, folder / "joints.csv", "time_s,q1,q2,q3,q4,q5,q6,q7")
                events = writer(stack, folder / "events.csv", "time_s,stage,point_id,trial,event")
                rng = np.random.default_rng(c["seed"] + STAGES.index(stage) + 1)
            for row, trial in visits:
                goal = np.array(row["q_target_rad"])
                target = arm.fk(goal)
                key = (tuple(start), tuple(goal))
                if key not in paths:
                    path = planned_path(start, goal, cfg, arm, consistent)
                    if check_paths:
                        checks = (path, arm, geo, cfg["soft_margin_deg"], cfg["clearance_m"], standing)
                        # Both checks bound the motion between samples. Refine when the
                        # coarser grid cannot establish the required margins.
                        try:
                            path_metrics(*checks, sample_step_rad=.024)
                        except ValueError:
                            path_metrics(*checks)
                    paths[key] = path
                path = paths[key]
                move_ticks = (
                    int(np.ceil(path.duration / backend.dt / control_ticks))
                    * control_ticks
                )
                hold_ticks = int(round(3.5 / backend.dt)) + sample_ticks
                join_time = path.segments[0].duration
                is_trace = recording and stage == "ap" and trial == 1 and row["point_id"] == "E"
                if recording:
                    tangent = arm.jacobian(goal)[:3] @ np.asarray(cfg["approach_offset_rad"])
                    tangent /= max(np.linalg.norm(tangent), 1e-12)
                if is_trace:
                    trace_reference = dict(stage=stage, point_id=row["point_id"], trial=trial,
                                           join_after_arrival_s=join_time - move_ticks * backend.dt)
                errors = []
                motion_errors = []
                hold_positions = []
                hold_times = []
                window_errors = []
                window_angles = []
                peak = np.zeros(7)
                saturation_count = 0
                max_shift = overshoot = 0.
                support_margin = np.inf
                join_sample_distance = np.inf
                measured_join_speed = None
                for k in range(move_ticks + hold_ticks):
                    if recording and k == move_ticks:
                        events.writerow(
                            [
                                tick * backend.dt,
                                stage,
                                row["point_id"],
                                trial,
                                "initial" if trial == 0 else "arrived",
                            ]
                        )
                    cmd = None
                    if tick % control_ticks == 0:
                        qd, vd, _ = path.sample(min(k * backend.dt, path.duration))
                        cmd = controller.update(*backend.observe(), qd, vd, period)
                        if recording:
                            saturation_count += int(controller.saturated.any())
                    if tick % sample_ticks == 0:
                        elapsed = (k - move_ticks) * backend.dt
                        in_window = 2.5 <= elapsed < 3.5
                        if recording or in_window:
                            q_truth = backend.truth
                            frames = arm.frames(q_truth)[0]
                            truth = frames[-1]
                            dx_mm = (truth[:3, 3] - target[:3, 3]) * 1000
                            error = np.linalg.norm(dx_mm)
                        if in_window:
                            relative_rotation = target[:3, :3].T @ truth[:3, :3]
                            window_errors.append(error)
                            window_angles.append(np.rad2deg(Rotation.from_matrix(relative_rotation).magnitude()))
                        if recording:
                            _, _, shift, support = standing.metrics(q_truth, frames)
                            max_shift = max(max_shift, shift)
                            support_margin = min(support_margin, support)
                            rb = world @ truth @ offset
                            pos = rb[:3, 3] + rng.normal(0, c["mocap_position_std_m"], 3)
                            rot = Rotation.from_rotvec(
                                rng.normal(0, c["mocap_rotation_std_rad"], 3)
                            ) * Rotation.from_matrix(rb[:3, :3])
                            now = tick * backend.dt
                            mocap.writerow([f"{now:.6f}", *pos, *rot.as_quat()])
                            # Drawing log noise must not advance the plant's feedback RNG.
                            qm, _ = plant.observe(rng=rng)
                            joints.writerow([f"{now:.6f}", *qm])
                            motion_errors.append(error * .001)
                            join_distance = abs(k * backend.dt - join_time)
                            if len(path.segments) > 1 and join_distance < join_sample_distance:
                                join_sample_distance = join_distance
                                measured_join_speed = float(np.linalg.norm(plant.data.qvel[plant.dofs]))
                            signed_mm = dx_mm @ tangent
                            if k * backend.dt >= join_time:
                                overshoot = max(overshoot, signed_mm)
                            if k >= move_ticks:
                                errors.append(error)
                                hold_times.append(elapsed)
                            if in_window:
                                hold_positions.append(truth[:3, 3])
                            if is_trace:
                                trace.append(
                                    [elapsed, error, *dx_mm, signed_mm,
                                     np.linalg.norm(plant.data.qvel[plant.dofs]),
                                     *path.sample(k * backend.dt)[1]]
                                )
                    tau = backend.step(cmd)
                    peak = np.maximum(peak, abs(tau))
                    tick += 1
                visit = dict(
                    stage=stage, point_id=row["point_id"], trial=trial,
                    steady_mean_error_mm=float(np.mean(window_errors)),
                    steady_mean_orientation_error_deg=float(np.mean(window_angles)),
                    peak_nm=peak.tolist(),
                )
                if recording:
                    times, errors = np.array(hold_times), np.array(errors)
                    visit.update(
                        settling_02mm_s=settling_time(times, errors, .2),
                        settling_005mm_s=settling_time(times, errors, .05),
                        max_hold_error_mm=float(errors.max()),
                        steady_peak_to_peak_mm=float(np.max(np.ptp(hold_positions, axis=0)) * 1000),
                        saturated_updates=saturation_count,
                        terminal_tangent_overshoot_mm=float(overshoot),
                        simulated_rebound_after_tcp_within_5mm_mm=1000 * near_target_rebound_m(motion_errors),
                        simulated_speed_at_splice_rad_s=measured_join_speed,
                        max_simulated_com_shift_mm=max_shift * 1000,
                        min_simulated_support_margin_mm=support_margin * 1000,
                    )
                visit_metrics.append(visit)
                global_peak = np.maximum(global_peak, peak)
                start = goal
                completed += int(trial > 0)
                if progress:
                    label = f"{completed}/{visit_count}" if trial else "初始化"
                    repetition = f" (第{trial}次)" if trial else ""
                    print(
                        f"[{stage.upper()} {label}] 点 {row['point_id']}{repetition}"
                        f" | 离目标位置误差: {visit['steady_mean_error_mm']:.3f} mm"
                        f" | 姿态误差: {visit['steady_mean_orientation_error_deg']:.3f}°"
                        f" | 峰值力矩: {np.max(peak / TAU_MAX) * 100:.1f}%",
                        flush=True,
                    )
    valid = [visit for visit in visit_metrics if visit["trial"] > 0]
    groups = {stage: [v for v in valid if v["stage"] == stage] for stage in stages}
    groups["total"] = valid
    summary = {}
    for stage, group in groups.items():
        positions = [v["steady_mean_error_mm"] for v in group]
        summary[stage] = dict(
            count=len(group), min_position_mm=min(positions), max_position_mm=max(positions),
            mean_position_mm=float(np.mean(positions)),
            max_orientation_deg=max(v["steady_mean_orientation_error_deg"] for v in group),
            peak_torque_percent=float(np.max(np.array([v["peak_nm"] for v in group]) / TAU_MAX) * 100),
        )
    if progress:
        print("\n到位汇总（误差为到位后 2.5–3.5 s 均值，力矩按各轴 URDF 峰值计）")
        for stage, metrics in summary.items():
            label = "合计" if stage == "total" else stage.upper()
            print(f"{label} {metrics['count']} 次 | 位置误差最大/平均: "
                  f"{metrics['max_position_mm']:.3f}/{metrics['mean_position_mm']:.3f} mm"
                  f" | 最大姿态误差: {metrics['max_orientation_deg']:.3f}°"
                  f" | 最高力矩比例: {metrics['peak_torque_percent']:.1f}%", flush=True)
    report = dict(
        controller=mode,
        consistent_approach=consistent,
        physics=dict(c),
        controller_config=cfg,
        seed=c["seed"],
        repeats=repeats,
        wall_time_s=time.perf_counter() - started,
        peak_nm=global_peak.tolist(),
        peak_fraction=(global_peak / TAU_MAX).tolist(),
        trace_reference=trace_reference,
        visits=visit_metrics,
        arrival_summary=summary,
    )
    if recording:
        report["world_torso_truth"] = world.tolist()
        # cfg may contain arrays because controller validates a shallow copy.
        (out / "run.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=lambda x: x.tolist()) + "\n"
        )
        np.savetxt(
            out / "trace.csv",
            np.array(trace).reshape(-1, 14),
            delimiter=",",
            header="time_after_arrival_s,error_mm,dx_mm,dy_mm,dz_mm,terminal_along_mm,measured_speed_rad_s,"
                   "ref_v1_rad_s,ref_v2_rad_s,ref_v3_rad_s,ref_v4_rad_s,ref_v5_rad_s,ref_v6_rad_s,ref_v7_rad_s",
            comments="",
        )
    return report


def evaluate_pipeline(out):
    out = Path(out).resolve()
    result = out / "evaluation"

    def run(script, args):
        p = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        if p.returncode:
            raise RuntimeError(p.stdout + p.stderr)
        print(p.stdout.strip(), flush=True)

    for stage, script in [
        ("rp", "eval_repeatability.py"),
        ("calib", "calibrate_world_to_torso.py"),
        ("ap", "eval_accuracy.py"),
    ]:
        args = [
            "--mocap",
            out / stage / "mocap.csv",
            "--events",
            out / stage / "events.csv",
            "--out",
            result / stage,
        ]
        if stage == "calib":
            args += [
                "--joints",
                out / stage / "joints.csv",
                "--model",
                ROOT / "models/h2/H2.urdf",
                "--offset",
                out / "offset.yaml",
            ]
        if stage == "ap":
            args += [
                "--waypoints",
                out / "waypoints.json",
                "--offset",
                out / "offset.yaml",
                "--calibration",
                result / "calib/world_to_torso_calib.yaml",
            ]
        run(script, args)

    def rows(path):
        with path.open() as f:
            return list(csv.DictReader(f))

    rp = rows(result / "rp/rp_summary.csv")
    ap = rows(result / "ap/ap_summary.csv")
    ad = rows(result / "ap/ap_distances.csv")
    cal = yaml.safe_load((result / "calib/world_to_torso_calib.yaml").read_text())
    report = json.loads((out / "run.json").read_text())
    visits = [v for v in report["visits"] if v["trial"] > 0]
    settles = [v["settling_02mm_s"] for v in visits]
    fine_settles = [v.get("settling_005mm_s") for v in visits]

    def logged_metric(key, aggregate):
        values = [v[key] for v in report["visits"] if v.get(key) is not None]
        return aggregate(values) if values else None

    summary = dict(
        rp_max_mm=max(float(v["rp_mm"]) for v in rp),
        calib_rmse_mm=cal["rmse_mm"],
        calib_max_mm=cal["max_error_mm"],
        loocv_rmse_mm=cal["loocv_rmse_mm"],
        ap_max_mm=max(float(v["ap_mm"]) for v in ap),
        ad_max_mm=max(float(v["abs_ad_mm"]) for v in ad),
        ap_rp_max_mm=max(float(v["rp_mm"]) for v in ap),
        settling_02mm_s=None if None in settles else max(settles),
        settled_before_2_5s=sum(s is not None and s <= 2.5 for s in settles),
        settling_005mm_s=None if None in fine_settles else max(fine_settles),
        settled_005mm_before_2_5s=(sum(s is not None and s <= 2.5 for s in fine_settles)
                                  if "settling_005mm_s" in visits[0] else None),
        visits=len(visits),
        peak_torque_percent=max(report["peak_fraction"]) * 100,
        peak_torque_nm=report["peak_nm"],
        torque_margin_nm=(TAU_MAX - report["peak_nm"]).tolist(),
        software_torque_margin_nm=(TAU_MAX * report["controller_config"]["torque_fraction"] - report["peak_nm"]).tolist(),
        saturated_updates=sum(v["saturated_updates"] for v in report["visits"]),
        steady_peak_to_peak_mm=max(v["steady_peak_to_peak_mm"] for v in visits),
        terminal_tangent_overshoot_mm=logged_metric("terminal_tangent_overshoot_mm", max),
        simulated_rebound_after_tcp_within_5mm_mm=logged_metric("simulated_rebound_after_tcp_within_5mm_mm", max),
        minimum_simulated_splice_speed_rad_s=logged_metric("simulated_speed_at_splice_rad_s", min),
        worst_steady_mean_error_mm=max(v["steady_mean_error_mm"] for v in visits),
        max_simulated_com_shift_mm=logged_metric("max_simulated_com_shift_mm", max),
        min_simulated_support_margin_mm=logged_metric("min_simulated_support_margin_mm", min),
        rp=rp,
        ap=ap,
        ad=ad,
    )
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return summary
