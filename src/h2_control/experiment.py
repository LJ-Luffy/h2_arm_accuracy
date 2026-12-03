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
from .geometry import SafetyGeometry
from .controller import PrecisionController, load_config
from .trajectory import plan_approach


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
            if np.linalg.norm(T[:3, 3] - row["target_position_m"]) > 1e-6:
                raise ValueError("Waypoint FK position mismatch")
            R = Rotation.from_quat(row["target_quaternion_xyzw"]).as_matrix()
            if Rotation.from_matrix(R @ T[:3, :3].T).magnitude() > 1e-6:
                raise ValueError("Waypoint FK rotation mismatch")
            if stage == "ap" and min(np.linalg.norm(T[:3, 3] - p) for p in allp) < 0.02:
                raise ValueError("AP must be independent")
            allp.append(T[:3, 3])
    return data


def schedule(points, stage, repeats=20):
    if stage == "calib":
        return [(p, 1) for p in points]
    return [(points[0], 0)] + [
        (p, trial) for trial in range(1, repeats + 1) for p in points
    ]


def validate_path(trajectory, model, geo, margin_deg=15.0, clearance=0.015):
    # Uniform joint displacement <= .01 rad per sample, plus swept-box margin
    # 8 mm for between-sample motion (arm radius < .8 m). This is conservative.
    minimum = float("inf")
    for seg in trajectory.segments:
        n = max(3, int(np.ceil(np.sum(abs(seg.end - seg.start)) / 0.01)) + 1)
        for alpha in np.linspace(0, 1, n):
            q = seg.start + (seg.end - seg.start) * alpha
            if model.limit_margin_deg(q) < margin_deg - 1e-8:
                raise ValueError("Path violates soft limit")
            minimum = min(minimum, geo.clearance(q))
        if minimum < clearance + 0.008:
            raise ValueError(f"Path clearance insufficient: {minimum * 1000:.1f} mm")
    return minimum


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


def preflight(data, cfg, consistent=True, *, reset_between_stages=True):
    arm = ArmKinematics(tcp_link=data["tcp_link"])
    geo = SafetyGeometry(arm)
    min_gap = float("inf")
    min_margin = float("inf")
    duration = 0.0
    cache = {}
    start = np.array(data["initial_q_rad"])
    for stage in ("rp", "calib", "ap"):
        if reset_between_stages:
            start = np.array(data["initial_q_rad"])
        for row, _ in schedule(data[stage], stage):
            target = np.array(row["q_target_rad"])
            key = (tuple(start), tuple(target))
            if key not in cache:
                path = planned_path(start, target, cfg, arm, consistent)
                gap = validate_path(
                    path, arm, geo, cfg["soft_margin_deg"], cfg["clearance_m"]
                )
                margin = min(arm.limit_margin_deg(q) for segment in path.segments
                             for q in (segment.start, segment.end))
                cache[key] = (path.duration, gap, margin)
            d, gap, margin = cache[key]
            duration += d + 3.5
            min_gap = min(min_gap, gap)
            min_margin = min(min_margin, margin)
            start = target
    return dict(
        unique_paths=len(cache),
        minimum_path_clearance_mm=min_gap * 1000,
        minimum_path_limit_margin_deg=min_margin,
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


def run_simulation(
    out,
    mode="adaptive_precision",
    *,
    controller_config=None,
    physics=None,
    waypoints=None,
    consistent=True,
    repeats=20,
    stages=("rp", "calib", "ap"),
    progress=True,
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = read_waypoints(waypoints)
    cfg = load_config() if controller_config is None else controller_config
    if cfg["tcp_link"] != data["tcp_link"]:
        raise ValueError("Controller / waypoint TCP mismatch")
    arm = ArmKinematics(tcp_link=data["tcp_link"])
    backend = SimulationBackend(physics)
    plant = backend.plant
    c = plant.config
    period = 1 / cfg["control_hz"]
    control_ticks = int(round(period / backend.dt))
    sample_ticks = int(round(1 / c["mocap_hz"] / backend.dt))
    if (
        abs(control_ticks * backend.dt - period) > 1e-9
        or abs(sample_ticks * backend.dt - 1 / c["mocap_hz"]) > 1e-9
    ):
        raise ValueError("Rates must divide physics clock")
    _, offset = read_offset(ROOT / "config/mount_and_markers.yaml")
    world = np.eye(4)
    world[:3, :3] = Rotation.from_euler("xyz", [2, -3, 17], degrees=True).as_matrix()
    world[:3, 3] = [1.2, -0.4, 1.0]
    (out / "offset.yaml").write_text(
        (ROOT / "config/mount_and_markers.yaml").read_text()
    )
    (out / "waypoints.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )
    trace = []
    visit_metrics = []
    global_peak = np.zeros(7)
    started = time.perf_counter()
    for stage in stages:
        folder = out / stage
        folder.mkdir(exist_ok=True)
        backend.reset(data["initial_q_rad"])
        controller = PrecisionController(mode, cfg, arm)
        rng = np.random.default_rng(c["seed"] + {"rp": 1, "calib": 2, "ap": 3}[stage])
        tick = 0
        start = np.array(data["initial_q_rad"])
        measured = backend.observe()
        with ExitStack() as stack:
            mocap = writer(
                stack, folder / "mocap.csv", "time_s,x_m,y_m,z_m,qx,qy,qz,qw"
            )
            joints = writer(stack, folder / "joints.csv", "time_s,q1,q2,q3,q4,q5,q6,q7")
            events = writer(
                stack, folder / "events.csv", "time_s,stage,point_id,trial,event"
            )
            for row, trial in schedule(data[stage], stage, repeats):
                goal = np.array(row["q_target_rad"])
                target = arm.fk(goal)
                path = planned_path(start, goal, cfg, arm, consistent)
                move_ticks = (
                    int(np.ceil(path.duration / backend.dt / control_ticks))
                    * control_ticks
                )
                hold_ticks = int(round(3.5 / backend.dt)) + sample_ticks
                errors = []
                hold_positions = []
                hold_times = []
                peak = np.zeros(7)
                last_cmd = None
                saturation_count = 0
                for k in range(move_ticks + hold_ticks):
                    now = tick * backend.dt
                    if k == move_ticks:
                        events.writerow(
                            [
                                now,
                                stage,
                                row["point_id"],
                                trial,
                                "initial" if trial == 0 else "arrived",
                            ]
                        )
                    if tick % control_ticks == 0:
                        measured = backend.observe()
                        qd, vd, _ = path.sample(min(k * backend.dt, path.duration))
                        last_cmd = controller.update(*measured, qd, vd, period)
                        saturation_count += int(controller.saturated.any())
                        cmd = last_cmd
                    else:
                        cmd = None
                    if tick % sample_ticks == 0:
                        truth = arm.fk(backend.truth)
                        rb = world @ truth @ offset
                        pos = rb[:3, 3] + rng.normal(0, c["mocap_position_std_m"], 3)
                        rot = Rotation.from_rotvec(
                            rng.normal(0, c["mocap_rotation_std_rad"], 3)
                        ) * Rotation.from_matrix(rb[:3, :3])
                        mocap.writerow([f"{now:.6f}", *pos, *rot.as_quat()])
                        qm, _ = backend.observe()
                        joints.writerow([f"{now:.6f}", *qm])
                        elapsed = (k - move_ticks) * backend.dt
                        error = np.linalg.norm(truth[:3, 3] - target[:3, 3]) * 1000
                        if k >= move_ticks:
                            errors.append(error)
                            hold_times.append(elapsed)
                            hold_positions.append(truth[:3, 3])
                        if stage == "ap" and trial == 1 and row["point_id"] == "D":
                            trace.append(
                                [
                                    elapsed,
                                    error,
                                    *((truth[:3, 3] - target[:3, 3]) * 1000),
                                ]
                            )
                    tau = backend.step(cmd)
                    peak = np.maximum(peak, abs(tau))
                    tick += 1
                errors = np.array(errors)
                times = np.array(hold_times)
                positions = np.array(hold_positions)
                # Last exit time from absolute 0.2 mm band, not a cherry-picked first entry.
                bad = np.flatnonzero(errors > 0.2)
                settling = (
                    0.0
                    if not len(bad)
                    else (
                        None
                        if bad[-1] == len(errors) - 1
                        else float(times[bad[-1] + 1])
                    )
                )
                steady = positions[times >= 2.5]
                jitter = float(np.max(np.ptp(steady, axis=0)) * 1000)
                visit_metrics.append(
                    dict(
                        stage=stage,
                        point_id=row["point_id"],
                        trial=trial,
                        settling_02mm_s=settling,
                        max_hold_error_mm=float(errors.max()),
                        steady_mean_error_mm=float(errors[times >= 2.5].mean()),
                        steady_peak_to_peak_mm=jitter,
                        peak_nm=peak.tolist(),
                        saturated_updates=saturation_count,
                    )
                )
                global_peak = np.maximum(global_peak, peak)
                start = goal
                if progress and (trial in (0, 1, 20) or stage == "calib"):
                    print(
                        f"{mode} {stage}/{row['point_id']}/{trial}: window {errors[times >= 2.5].mean():.4f} mm",
                        flush=True,
                    )
    report = dict(
        controller=mode,
        consistent_approach=consistent,
        physics=dict(c),
        controller_config=cfg,
        seed=c["seed"],
        repeats=repeats,
        wall_time_s=time.perf_counter() - started,
        world_torso_truth=world.tolist(),
        peak_nm=global_peak.tolist(),
        peak_fraction=(global_peak / TAU_MAX).tolist(),
        visits=visit_metrics,
    )
    # cfg may contain arrays because controller validates a shallow copy.
    (out / "run.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=lambda x: x.tolist())
        + "\n"
    )
    np.savetxt(
        out / "trace.csv",
        np.array(trace).reshape(-1, 5),
        delimiter=",",
        header="time_after_arrival_s,error_mm,dx_mm,dy_mm,dz_mm",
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
        visits=len(visits),
        peak_torque_percent=max(report["peak_fraction"]) * 100,
        peak_torque_nm=report["peak_nm"],
        torque_margin_nm=(TAU_MAX - report["peak_nm"]).tolist(),
        saturated_updates=sum(v["saturated_updates"] for v in report["visits"]),
        steady_peak_to_peak_mm=max(v["steady_peak_to_peak_mm"] for v in visits),
        rp=rp,
        ap=ap,
        ad=ad,
    )
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return summary
