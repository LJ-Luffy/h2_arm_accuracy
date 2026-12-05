"""Offline diagnostics for lowstate and command telemetry."""

import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from h2_accuracy.io_utils import read_events, sampling_window
from .experiment import settling_time
from .model import MODEL, ArmKinematics, TAU_MAX

JOINT_BAND_RAD = .001
TCP_BAND_MM = .05
STATIC_SPEED_RAD_S = .02
TELEMETRY_AXES = ("q", "dq", "q_des", "dq_des", "tau_ff", "tau_est")
TELEMETRY_COLUMNS = "time_s,stage,point_id,trial,phase," + ",".join(
    f"{axis}{i}" for axis in TELEMETRY_AXES for i in range(1, 8)
)
REPORT_FILENAME = "real_tuning_report.md"
SUMMARY_FILENAME = "real_tuning_summary.json"


def load_telemetry(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(TELEMETRY_COLUMNS.split(",")) <= set(reader.fieldnames or []):
            raise ValueError("telemetry.csv 缺少实机遥测列")
        records = list(reader)
    if not records:
        raise ValueError("telemetry.csv 没有遥测帧")
    labels = [(row["stage"], row["point_id"], int(row["trial"])) for row in records]
    phase = np.array([row["phase"] for row in records])
    time = np.array([float(row["time_s"]) for row in records])
    axes = {key: np.array([[float(row[f"{key}{j}"]) for j in range(1, 8)] for row in records])
            for key in TELEMETRY_AXES}
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("telemetry.csv 时间须严格递增且有限")
    if not all(np.isfinite(v).all() for v in axes.values()):
        raise ValueError("telemetry.csv 关节、指令与力矩字段须为有限数字")
    return labels, phase, time, axes


def fit_neck_load(arm, q, residual):
    """A mass-only comparison across static poses, before considering a model edit."""
    transform = arm.tree.poses(arm.tcp_link)[0]["r_mount_neck"]
    _, neck_com, _ = arm.tree.inertias["r_mount_neck"]
    center = transform[:3, :3] @ neck_com + transform[:3, 3]
    sensitivities = []
    for joints in q:
        frames, pivots, axes = arm.frames(joints)
        wrist = frames[-1]
        lever = wrist[:3, :3] @ center + wrist[:3, 3] - pivots
        sensitivities.append(9.81 * np.cross(axes, lever)[:, 2])
    sensitivity = np.asarray(sensitivities)
    # Per-axis offsets can mimic payload at a single pose. Remove them before fitting.
    sensitivity -= sensitivity.mean(axis=0)
    observed = residual - residual.mean(axis=0)
    norm = float(np.sum(sensitivity**2))
    if len(q) < 3 or norm < .05 or np.ptp(q, axis=0).max() < .1:
        return None
    mass = float(np.sum(sensitivity * observed) / norm)
    base_energy = float(np.sum(observed**2))
    explained = 1 - float(np.sum((observed - mass * sensitivity)**2)) / base_energy if base_energy else 0.
    return dict(delta_mass_proxy_kg=mass, explained_fraction=explained)


def recommendations(joints, visits, settle, load_fit):
    advice = []
    for joint in joints:
        name = f"J{joint['joint']}"
        peak = joint["peak_torque_percent"] or 0.
        tracking = joint["max_motion_tracking_rad"] or 0.
        overshoot = joint["max_overshoot_rad"] or 0.
        p2p = joint["steady_peak_to_peak_rad"] or 0.
        residual = joint["max_abs_static_tau_est_minus_g_nm"] or 0.
        compensation = joint["max_abs_static_tau_ff_minus_g_nm"] or 0.
        if peak >= 60:
            advice.append(f"{name} 峰值力矩为 URDF 峰值的 {peak:.1f}%。先降低增益或速度，复查负载与线缆。")
        elif overshoot > .002 or p2p > .002:
            advice.append(f"{name} 有过冲或稳态抖动。检查间隙和摩擦，单独小幅增加 kd，必要时降低 kp 或 ki，再复测同一阶段。")
        elif tracking > .01:
            advice.append(f"{name} 运动跟踪偏差超过 0.01 rad 且力矩有余量。可先降低规划速度，或小幅提高 kp 后复测。")
        if residual > max(.2, .03 * TAU_MAX[joint["joint"] - 1]) or compensation > .3:
            advice.append(f"{name} 保持时重力残差或前馈补偿偏大。先核对 tau_est 符号、重力方向和称重。"
                          "若模型已匹配且静差仍持续，再小幅调整 ki 并检查振荡。")
    if load_fit and load_fit["explained_fraction"] > .6 and abs(load_fit["delta_mass_proxy_kg"]) > .03:
        advice.append(f"跨姿态残差的等效质量拟合为 Δm {load_fit['delta_mass_proxy_kg']:+.3f} kg。"
                      "摩擦、重力方向和安装误差也会影响拟合。按颈段独立称重的结果填写 measured_neck_mass_kg。")
    else:
        advice.append("若负载模型有偏差，先单独称量颈段、支架与线缆。measured_neck_mass_kg 只填实测颈段质量。")
    completed = [v for v in visits if v["window_frames"]]
    late = [v for v in completed if any(s is None or s > settle for s in v["settling_s"])]
    if late:
        advice.append(f"{len(late)}/{len(completed)} 次在等待 {settle:g} s 后仍未稳定进入 ±0.001 rad。"
                      "误差仍在衰减时，可延长 --dwell-s 再复测。出现持续静差时，先检查负载和 kp/ki。")
    elif not completed:
        advice.append("本次稳态数据不足。复测同一阶段并取得完整窗口后，再评估停留时间和增益。")
    if completed and not late and any(v["has_motion"] for v in completed) and all(
        j["max_motion_tracking_rad"] is None or (
            j["peak_torque_percent"] < 40 and j["max_motion_tracking_rad"] <= .01
            and (j["max_overshoot_rad"] or 0.) <= .002 and (j["steady_peak_to_peak_rad"] or 0.) <= .002
        ) for j in joints
    ):
        advice.append("动作和保持均有力矩余量。调参时核对 real_run.json 中实际 kp、kd、ki 和规划速度，"
                      "用 --points 在同一速度下复测少量代表点。")
    else:
        advice.append("复测同一阶段，确认跟踪、过冲及力矩余量后再调整增益或规划速度。")
    return advice


def analyze(directory):
    """Write tuning reports from saved telemetry, including partial runs."""
    folder = Path(directory)
    metadata = folder / "real_run.json"
    info = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
    if not isinstance(info, dict):
        raise ValueError("real_run.json 须为对象")
    if info and info.get("arm_model_sha256") not in (None, sha256(MODEL.read_bytes()).hexdigest()):
        raise ValueError("当前 URDF 与采集时的重力模型不同，请使用采集时的模型分析")
    settle, window = sampling_window(info or None)
    labels, phases, stamps, data = load_telemetry(folder / "telemetry.csv")
    events = folder / "events.csv"
    event_times = {}
    if events.is_file():
        with events.open(encoding="utf-8-sig") as stream:
            next(stream, None)
            has_events = any(line.strip() for line in stream)
        if has_events:
            event_times = {(e.stage, e.point_id, e.trial): e.time for e in read_events(events)}
    arm = ArmKinematics()
    hold_phases = ("hold", "settle", "window")
    considered = np.isin(phases, ("move", *hold_phases))
    considered &= np.array([label[0] not in {"session", "transfer", "return"} for label in labels])
    moving_all = considered & (phases == "move")
    motion_tracking = np.max(abs(data["q_des"][moving_all] - data["q"][moving_all]), axis=0).tolist() if moving_all.any() else [None] * 7
    motion_peak = (100 * np.max(abs(data["tau_est"][moving_all]), axis=0) / TAU_MAX).tolist() if moving_all.any() else [None] * 7
    velocity_rms = (np.sqrt(np.mean((data["dq"][moving_all] - data["dq_des"][moving_all])**2, axis=0))
                    .tolist()) if moving_all.any() else [None] * 7
    peak = 100 * np.max(abs(data["tau_est"]), axis=0) / TAU_MAX
    intervals = np.diff(stamps)
    target_hz = info.get("control_hz", 100.)
    if not isinstance(target_hz, (int, float)) or isinstance(target_hz, bool) or not np.isfinite(target_hz) or target_hz <= 0:
        raise ValueError("real_run.json 中的 control_hz 须为有限正数")
    target_period = 1. / target_hz
    median = float(np.median(intervals)) if intervals.size else None
    period = target_period if "control_hz" in info or median is None else median
    timing = dict(target_hz=target_hz, frames=int(stamps.size),
                  median_interval_ms=median * 1000 if median is not None else None,
                  p95_interval_ms=float(np.percentile(intervals, 95) * 1000) if intervals.size else None,
                  max_interval_ms=float(intervals.max() * 1000) if intervals.size else None,
                  intervals_over_1_5_periods=int(np.count_nonzero(intervals > 1.5 * target_period)))
    visits = []
    gravity_means, compensation_means, static_refs = [], [], []
    for label, group in groupby(range(len(labels)), key=labels.__getitem__):
        ix = np.array(list(group))
        ix = ix[considered[ix]]
        if not len(ix):
            continue
        moving = ix[phases[ix] == "move"]
        holding = ix[np.isin(phases[ix], hold_phases)]
        row = dict(stage=label[0], point_id=label[1], trial=label[2], has_motion=bool(moving.size),
                   window_frames=0, settling_s=[None] * 7, tcp_settling_s=None,
                   overshoot_rad=[None] * 7, steady_peak_to_peak_rad=[None] * 7,
                   steady_tcp_mean_mm=None, steady_tcp_max_mm=None)
        visits.append(row)
        if holding.size < 2:
            continue
        t = stamps[holding] - event_times.get(label, stamps[holding[0]])
        goal = data["q_des"][holding[-1]]
        q = data["q"][holding]
        error = goal - q
        actual_tcp = np.array([arm.fk(meas)[:3, 3] for meas in q])
        tcp_error = np.linalg.norm(actual_tcp - arm.fk(goal)[:3, 3], axis=1) * 1000
        row["settling_s"] = [settling_time(t, abs(axis), JOINT_BAND_RAD) for axis in error.T]
        row["tcp_settling_s"] = settling_time(t, tcp_error, TCP_BAND_MM)
        if moving.size:
            direction = np.sign(goal - data["q_des"][moving[0]])
            overshoot = np.max((data["q"][ix] - goal) * direction, axis=0)
            row["overshoot_rad"] = np.maximum(overshoot, 0.).tolist()
        # Current logs mark the window before rounding timestamps to Unix seconds.
        # Falls back to the historical arrival-relative window for older logs.
        in_window = phases[holding] == "window"
        if not in_window.any():
            in_window = (t >= settle - 1e-8) & (t < settle + window - 1e-8)
        if in_window.sum() < max(2, .9 * window / period):
            continue
        if np.diff(np.r_[settle, t[in_window], settle + window]).max() > max(2.1 * period, .1 * window):
            continue
        row.update(window_frames=int(in_window.sum()), steady_peak_to_peak_rad=np.ptp(q[in_window], axis=0).tolist(),
                   steady_tcp_mean_mm=float(np.mean(tcp_error[in_window])),
                   steady_tcp_max_mm=float(np.max(tcp_error[in_window])))
        indices = holding[in_window]
        indices = indices[(np.max(abs(data["dq"][indices]), axis=1) < STATIC_SPEED_RAD_S)
                          & (np.max(abs(data["dq_des"][indices]), axis=1) < 1e-6)]
        if indices.size:
            g = np.array([arm.gravity(meas) for meas in data["q"][indices]])
            est = (data["tau_est"][indices] - g).mean(axis=0)
            compensation = (data["tau_ff"][indices] - g).mean(axis=0)
            gravity_means.append(est)
            compensation_means.append(compensation)
            static_refs.append(data["q"][indices].mean(axis=0))
            row.update(static_frames=int(indices.size), tau_est_minus_g_nm=est.tolist(),
                       tau_ff_minus_g_nm=compensation.tolist())

    def axis_max(field, axis):
        values = [v[field][axis] for v in visits if v[field][axis] is not None]
        return max(values) if values else None

    def static_stat(values, calculation, axis):
        return float(calculation(np.asarray(values)[:, axis])) if values else None

    joints = [
        dict(joint=i + 1, peak_torque_percent=float(peak[i]), max_motion_tracking_rad=motion_tracking[i],
             motion_peak_torque_percent=motion_peak[i],
             motion_velocity_error_rms_rad_s=velocity_rms[i],
             static_tau_est_minus_g_nm=static_stat(gravity_means, np.mean, i),
             static_tau_ff_minus_g_nm=static_stat(compensation_means, np.mean, i),
             max_abs_static_tau_est_minus_g_nm=static_stat(gravity_means, lambda x: np.max(abs(x)), i),
             max_abs_static_tau_ff_minus_g_nm=static_stat(compensation_means, lambda x: np.max(abs(x)), i),
             max_overshoot_rad=axis_max("overshoot_rad", i), max_settling_s=axis_max("settling_s", i),
             unsettled_visits=sum(v["window_frames"] > 0 and v["settling_s"][i] is None for v in visits),
             steady_peak_to_peak_rad=axis_max("steady_peak_to_peak_rad", i))
        for i in range(7)
    ]
    fit = fit_neck_load(arm, static_refs, np.asarray(gravity_means)) if static_refs else None
    advice = recommendations(joints, visits, settle, fit)
    if timing["intervals_over_1_5_periods"]:
        advice.insert(0, f"遥测中有 {timing['intervals_over_1_5_periods']} 个间隔超过目标周期的 1.5 倍。"
                         "先排查控制线程耗时、系统负载和通信，再调整增益。")
    result = dict(settle_s=settle, window_s=window, joint_error_band_rad=JOINT_BAND_RAD, tcp_error_band_mm=TCP_BAND_MM,
                  timing=timing, joints=joints, visits=visits, neck_load_fit=fit, recommendations=advice)
    (folder / SUMMARY_FILENAME).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    (folder / REPORT_FILENAME).write_text(format_report(result), encoding="utf-8")
    return result


def format_report(result):
    def val(x, digits=3):
        return "—" if x is None else f"{x:.{digits}f}"

    settle, window = result["settle_s"], result["window_s"]
    timing = result["timing"]
    lines = ["# H2 实机遥测诊断", "",
             f"稳态窗为到位后 [{settle:g}, {settle + window:g}) s。关节收敛误差带为 ±{JOINT_BAND_RAD:g} rad，"
             f"TCP 收敛误差带为 {TCP_BAND_MM:g} mm。TCP 由关节反馈和 URDF 计算，属于模型内的跟踪误差。", "",
             "TCP 平均误差是逐帧距离的均值 mean(‖FK(q_meas) − FK(q_target)‖)。"
             "OptiTrack 的 AP/RP 由同步动捕数据测得。", "",
             f"遥测目标为 {timing['target_hz']:g} Hz，间隔中位数 / P95 / 最大值为 "
             f"{val(timing['median_interval_ms'])} / {val(timing['p95_interval_ms'])} / "
             f"{val(timing['max_interval_ms'])} ms。"
             f"超过 1.5 个周期的间隔 {timing['intervals_over_1_5_periods']} 个。", "",
             "速度偏差 RMS 为运动段 sqrt(mean((dq_meas − dq_des)²))，包含速度测量噪声。"
             "在同一路径、速度与采样率下，结合时序和现场观察判断运动波动。", "",
             "前馈减去模型重力后的差值包含积分及启用时的低速补偿。", "",
             "| 轴 | 实测−重力 N·m | 前馈−重力 N·m | 最大运动误差 rad | 速度偏差 RMS rad/s | 运动力矩 % | 整段力矩 % |"
             " 超调 rad | 最慢收敛 s | 未收敛次数 | 稳态峰峰值 rad |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for j in result["joints"]:
        fields = [val(j[k], n) for k, n in (
            ("static_tau_est_minus_g_nm", 3), ("static_tau_ff_minus_g_nm", 3),
            ("max_motion_tracking_rad", 5), ("motion_velocity_error_rms_rad_s", 5), ("motion_peak_torque_percent", 1),
            ("peak_torque_percent", 1), ("max_overshoot_rad", 5), ("max_settling_s", 3),
            ("unsettled_visits", 0), ("steady_peak_to_peak_rad", 5),
        )]
        lines.append(f"| J{j['joint']} | " + " | ".join(fields) + " |")
    if result["visits"]:
        lines.extend(["", "## 各次走位的 FK 估计", "",
                      "| 阶段 | 点 | 试次 | 窗内帧数 | TCP 平均误差 mm | TCP 最大误差 mm | TCP 收敛 s |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        for v in result["visits"]:
            lines.append(f"| {v['stage']} | {v['point_id']} | {v['trial']} | {v['window_frames']} | "
                         f"{val(v['steady_tcp_mean_mm'])} | {val(v['steady_tcp_max_mm'])} | {val(v['tcp_settling_s'])} |")
    else:
        lines.extend(["", "本次只有接管、过渡或归位记录，整段力矩见上表。"])
    lines.extend(["", "## 调参建议", "", *[f"- {x}" for x in result["recommendations"]], ""])
    return "\n".join(lines)
