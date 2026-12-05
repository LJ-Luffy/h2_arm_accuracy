#!/usr/bin/env python3
"""在本地比较两组右臂控制配置。仅使用 MuJoCo 和离线分析。"""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from h2_control.controller import PrecisionController, load_config
from h2_control.experiment import STAGES, evaluate_pipeline, read_waypoints, run_simulation, schedule, settling_time
from h2_control.model import ArmKinematics, TAU_MAX
from h2_control.real import CommandGuard, check_reference_tracking
from h2_control.trajectory import plan_approach
from h2_sim.runtime import ArmSDKCommand, ArmSimulation, JOINTS, SIM_SCENE, physics_config


def comparison_schedule(points, stage):
    if stage == "calib":
        return ([(p, 1) for p in points] + [(p, 2) for p in points[-2::-1]]
                + [(p, 3) for p in points[1:14]])
    return schedule(points, stage, repeats=14 if stage == "rp" else 16)


def high_friction_profile():
    nominal = physics_config(profile="perturbed")
    return dict(motor_noise_hz=100, static_disturbance_nm=[1.8, .4, .65, 1.25, .45, .25, .30],
                perturbed=dict(coulomb_static=(1.5 * np.asarray(nominal["coulomb_static"])).tolist(),
                               coulomb_dynamic=(1.3 * np.asarray(nominal["coulomb_dynamic"])).tolist(),
                               encoder_position_std_rad=8e-6))


def extrema(values):
    return np.stack((np.min(values, axis=0), np.median(values, axis=0), np.max(values, axis=0))).T.tolist()


def joint_response(config, arm, waypoints):
    physical = physics_config(profile="perturbed")
    q = [point["q_target_rad"] for stage in STAGES for point in waypoints[stage]]
    bare_mass = np.array([np.diag(arm.mass_matrix(angles)) for angles in q])
    inertia = bare_mass + np.asarray(physical["armature"])
    jacobian = np.array([np.linalg.norm(arm.jacobian(angles)[:3], axis=0) for angles in q])
    kp = np.asarray(config["kp"])
    damping = config["kd"] + np.asarray(physical["joint_damping"])
    return dict(bare_inertia_kg_m2=extrema(bare_mass), effective_inertia_kg_m2=extrema(inertia),
                linear_jacobian_m_rad=extrema(jacobian),
                frequency_hz=extrema(np.sqrt(kp / inertia) / (2 * np.pi)),
                damping_ratio=extrema(damping / (2 * np.sqrt(kp * inertia))),
                integral_time_s=[float(p/i) if i else None for p, i in zip(kp, config["ki"])],
                proportional_at_008_rad_nm=(.08 * kp).tolist(),
                proportional_at_008_rad_percent=(100 * .08 * kp / TAU_MAX).tolist())


def blockage_scene(output, tcp):
    tree = ET.parse(SIM_SCENE)
    equality = ET.SubElement(tree.getroot(), "equality")
    ET.SubElement(equality, "weld", name="tcp_fixture", body1="world", body2=tcp,
                  active="false", solref="0.008 1", solimp="0.999 0.999 0.001")
    ET.SubElement(equality, "joint", name="swivel_guide", joint1=JOINTS[2],
                  active="false", solref="0.008 1", solimp="0.999 0.999 0.001")
    tree.write(output, encoding="utf-8")


def stall(config, arm, start, target):
    with TemporaryDirectory(prefix="h2-stall-") as tmp:
        scene = Path(tmp) / "stall.xml"
        blockage_scene(scene, config["tcp_link"])
        sim = ArmSimulation(scene, profile="perturbed")
    sim.reset(start)
    m, d = sim.model, sim.data
    tcp = m.body(config["tcp_link"]).id
    weld, guide = [m.equality(name).id for name in ("tcp_fixture", "swivel_guide")]
    controller = PrecisionController(config.get("mode", "adaptive_precision"), config, arm)
    guard = CommandGuard(arm, config)
    path = plan_approach(start, target, config)
    step = m.opt.timestep
    period = 1 / config["control_hz"]
    ticks = round(period / step)
    hit = round(.40 * path.duration / period) * ticks
    peak = np.zeros(7)
    forces = []
    measured = []
    for k in range(int(path.duration / step) + 1):
        if k == hit:
            mujoco.mj_forward(m, d)
            m.eq_data[weld, 3:6] = d.xpos[tcp]
            m.eq_data[weld, 6:10] = d.xquat[tcp]
            m.eq_data[guide, 0] = d.qpos[sim.qids[2]] - m.qpos0[sim.qids[2]]
            d.eq_active[[weld, guide]] = True
            mujoco.mj_forward(m, d)
            weld_rows = (d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == weld)
            if weld_rows.sum() != 6 or np.max(abs(d.efc_pos[weld_rows])) > 1e-9:
                raise RuntimeError("TCP fixture did not engage at the current pose")
        cmd = None
        if k % ticks == 0:
            q, dq = sim.observe()
            reference, v, _ = path.sample(k * step)
            try:
                check_reference_tracking(reference, q, config["max_tracking_error_rad"])
                fields = controller.update(q, dq, reference, v, period)
                guard.check(fields, q, dq)
            except RuntimeError as exc:
                if k <= hit:
                    raise
                if not str(exc).startswith("Reference tracking error"):
                    raise RuntimeError(f"Unexpected first protection in stall: {exc}") from exc
                return dict(guard=str(exc), impact_reference_time_s=hit * step,
                            trigger_after_contact_s=(k-hit) * step,
                            peak_torque_nm=peak.tolist(), peak_torque_percent=(100*peak/TAU_MAX).tolist(),
                            peak_contact_n=float(max(forces)),
                            peak_contact_after_50ms_n=float(max(forces[round(.05/step):], default=0.)),
                            impulse_before_trigger_ns=float(np.sum(forces) * step),
                            max_joint_travel_after_contact_rad=float(np.max(np.ptp(measured, axis=0))))
            cmd = ArmSDKCommand(*fields.as_tuple())
        tau = sim.step(cmd)
        if k >= hit:
            peak = np.maximum(peak, abs(tau))
            weld_rows = (d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == weld)
            forces.append(np.linalg.norm(d.efc_force[weld_rows][:3]))
            measured.append(d.qpos[sim.qids].copy())
    raise RuntimeError("Stall did not trip the tracking protection")


def hover(config, arm, goal, *, apply_pulse):
    sim = ArmSimulation(profile="perturbed", config=None if apply_pulse else high_friction_profile())
    sim.reset(goal)
    m, d = sim.model, sim.data
    body = m.body(config["tcp_link"]).id
    controller = PrecisionController(config.get("mode", "adaptive_precision"), config, arm)
    period = 1 / config["control_hz"]
    dt = m.opt.timestep
    ticks = round(period / dt)
    starts, ends = 4., 4.06
    wrench = [0., 0., 6., 0., .45, 0.]
    reference = arm.fk(goal)[:3, 3]
    values = []
    for k in range(round((9. if apply_pulse else 35.) / dt)):
        now = k * dt
        d.xfrc_applied[body] = wrench if apply_pulse and starts <= now < ends else 0.
        cmd = None
        if k % ticks == 0:
            cmd = ArmSDKCommand(*controller.update(*sim.observe(), goal, np.zeros(7), period).as_tuple())
            values.append([now, *((arm.fk(d.qpos[sim.qids])[:3, 3] - reference)*1000), *d.qvel[sim.dofs]])
        sim.step(cmd)
    a = np.asarray(values)
    if apply_pulse:
        before = a[(a[:, 0] >= starts - .5) & (a[:, 0] < starts), 1:4].mean(axis=0)
        impact = a[a[:,0] >= starts]
        after = impact[impact[:, 0] >= ends]
        return dict(wrench_n_nm=wrench, duration_s=round(ends-starts, 2),
                    peak_excursion_mm=float(np.max(np.linalg.norm(impact[:, 1:4] - before, axis=1))),
                    opposite_z_rebound_mm=float(max(0., np.max(before[2] - after[:, 3]))),
                    recovery_005mm_s=settling_time(after[:, 0] - ends, np.linalg.norm(after[:, 1:4], axis=1), .05),
                    final_max_error_mm=float(np.max(np.linalg.norm(a[a[:, 0] >= 8., 1:4], axis=1))))
    steady = a[a[:, 0] >= 5.]
    means = steady[:, 1:4].reshape(30, -1, 3).mean(axis=1)
    return dict(max_error_mm=float(np.max(np.linalg.norm(steady[:, 1:4], axis=1))),
                range_of_1s_means_xyz_mm=np.ptp(means, axis=0).tolist(),
                joint_speed_rms_rad_s=np.sqrt(np.mean(steady[:, 4:]**2, axis=0)).tolist())


def evaluate_comparison(out, run):
    summary = evaluate_pipeline(out, rp_repeats=14, ap_repeats=16)
    visits = [visit for visit in run["visits"] if visit["trial"] > 0]
    summary["stage_counts"] = {stage: run["arrival_summary"][stage]["count"] for stage in STAGES}
    for field in ("steady_joint_speed_rms_rad_s", "steady_joint_peak_to_peak_rad"):
        summary[f"max_{field}"] = np.max([visit[field] for visit in visits], axis=0).tolist()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-config", required=True, type=Path)
    parser.add_argument("--new-config", type=Path, default=ROOT / "config/arm_controller.yaml")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for label, path, profile in (("old", args.old_config, None),
                                 ("with_ki", args.new_config, "with_ki"), ("no_ki", args.new_config, "no_ki")):
        config = load_config(path, profile)
        arm = ArmKinematics(tcp_link=config["tcp_link"])
        waypoints = read_waypoints()
        d, e, _ = [np.asarray(p["q_target_rad"]) for p in waypoints["ap"]]
        report = dict(frequency=joint_response(config, arm, waypoints), stall=stall(config, arm, d, e),
                      pulse=hover(config, arm, e, apply_pulse=True), high_friction_hover=hover(config, arm, e, apply_pulse=False))
        for case, physics in (("baseline", None), ("high_friction", high_friction_profile())):
            out = args.out / label / case
            print(f"{label} / {case} · 开始 138 次到位对照", flush=True)
            run = run_simulation(out, controller_config=config, physics=physics, visit_schedule=comparison_schedule,
                                 progress=False)
            report[case] = evaluate_comparison(out, run)
        (args.out / f"{label}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
