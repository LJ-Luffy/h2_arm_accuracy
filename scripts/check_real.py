#!/usr/bin/env python3
"""H2 运控接管前体检、低增益探针与离线调参诊断。"""

import argparse
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2_accuracy.io_utils import sampling_window
from h2_control.controller import load_config
from h2_control.experiment import read_waypoints
from h2_control.model import ArmKinematics, TAU_MAX
from h2_control.real import STANDING_FSM_IDS, LowStateReader, arm_feedback, held_joint_state
from h2_control.real_session import Leg, checked_path, control_interface, execute_real, real_geometry
from h2_control.trajectory import MinimumJerk, plan_approach


def status(interface, arm, cfg, initial):
    with LowStateReader(interface, arm, cfg) as reader:
        ret, fsm = reader.fsm()
        state = reader.snapshot()
    feedback = arm_feedback(state)
    held, valid = held_joint_state(state, arm)
    standing_ok = ret == 0 and fsm in STANDING_FSM_IDS
    print(f"运控网口 {interface} | 站立 FSM {fsm} (RPC {ret}) | {'通过' if standing_ok else '未通过'}")
    print("右臂  角度 °      角度 rad   速度 rad/s   实测力矩 N·m   重力模型 N·m   实测−模型 N·m")
    q_ok = np.isfinite(feedback.q).all()
    gravity = arm.gravity(feedback.q) if q_ok else np.full(7, np.nan)
    for i, (q, dq, tau, g) in enumerate(zip(feedback.q, feedback.dq, feedback.tau_est, gravity), 1):
        print(f"J{i:<4} {np.rad2deg(q):>9.3f}  {q:>10.5f}  {dq:>11.5f}  "
              f"{tau:>13.3f}  {g:>13.3f}  {tau - g:>13.3f}")
    print("左臂与头部反馈")
    for name, q in held.items():
        result = "有效" if valid[name] else "无效"
        print(f"  {name:<26} {np.rad2deg(q):8.3f}°  {q:9.5f} rad  {result}")
    if not q_ok:
        print("右臂角度无效，无法计算 TCP 和过渡路径。")
        return False
    tcp = arm.fk(feedback.q)[:3, 3]
    margin = arm.limit_margin_deg(feedback.q)
    soft_ok = margin >= cfg["soft_margin_deg"]
    motor_ok = (np.isfinite(feedback.dq).all() and np.isfinite(feedback.tau_est).all()
                and np.all(abs(feedback.tau_est) <= .9 * TAU_MAX))
    print("TCP 在 torso_link 内（m）" + "  ".join(f"{axis}={value:+.5f}" for axis, value in zip("XYZ", tcp)))
    print(f"右臂最小硬限位裕度 {margin:.2f}° | {'软限位内' if soft_ok else '软限位外'}"
          f" | 速度/力矩反馈{'有效' if motor_ok else '异常'}")
    if not all(valid.values()) or margin <= 0:
        print("过渡预检未通过，关节反馈无效或已触及硬限位。")
        return False
    geo, heavy = real_geometry(arm, held)
    path = plan_approach(feedback.q, initial, cfg)
    try:
        metrics = checked_path(path, arm, geo, heavy, cfg, min(cfg["soft_margin_deg"], margin))
    except ValueError as exc:
        print(f"过渡到 initial_q 未通过 · {exc}")
        return False
    print(f"过渡到 initial_q 通过 | 净空下界 {metrics['clearance_bound_m'] * 1000:.1f} mm"
          f" | 限位裕度 {metrics['limit_margin_bound_deg']:.2f}°"
          f" | 加重 ΔCoM 上界 {metrics['max_com_shift_bound_m'] * 1000:.1f} mm"
          f" | 支撑裕度下界 {metrics['min_support_margin_bound_m'] * 1000:.1f} mm")
    return standing_ok and motor_ok and soft_ok


def probe(args, arm, cfg, initial):
    if not 0 < args.gain_scale <= .5:
        raise ValueError("探针 --gain-scale 须在 (0, 0.5] 内")
    if not np.isfinite(args.hold_s) or args.hold_s <= 0:
        raise ValueError("--hold-s 须为正数")
    if not args.hold_only and not 0 < abs(args.step_rad) <= .05:
        raise ValueError("微动幅度须满足 0 < |--step-rad| ≤ 0.05 rad")
    settle, window = sampling_window(cfg)
    dwell = settle + window
    args.controller = cfg.get("mode", "adaptive_precision")
    cfg = {**cfg, "velocity": np.minimum(np.asarray(cfg["velocity"]) * args.gain_scale, .04),
           "acceleration": np.minimum(cfg["acceleration"], .08)}

    def make_legs(q, geo, heavy, config, margin):
        hold = plan_approach(q, q, config)
        if args.hold_only:
            checked_path(hold, arm, geo, heavy, config, margin)
            return [Leg("probe", "hold", 1, hold, args.hold_s)]
        target = q.copy()
        target[args.joint - 1] += args.step_rad
        out = MinimumJerk.plan(q, target, config["velocity"], config["acceleration"], min_duration=1.5)
        back = MinimumJerk.plan(target, q, config["velocity"], config["acceleration"], min_duration=1.5)
        for path in (out, back):
            checked_path(path, arm, geo, heavy, config)
        return [Leg("probe", "hold", 1, hold, 2.),
                Leg("probe", f"J{args.joint}_out", 1, out, dwell),
                Leg("probe", f"J{args.joint}_back", 1, back, dwell)]

    print(f"运控网口 {args.interface} | 探针右臂增益 {args.gain_scale:.0%}", flush=True)
    execute_real(args, arm, cfg, initial, make_legs)
    print(f"遥测已写入 {args.out / 'telemetry.csv'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    health = commands.add_parser("status", help="只读站立 FSM、当前反馈与过渡预检")
    motion = commands.add_parser("probe", help="低增益原地保持或单轴往返微动")
    offline = commands.add_parser("analyze", help="离线读取遥测并生成调参报告")
    for hardware in (health, motion):
        hardware.add_argument("--interface", help="覆盖 config/robot_connection.yaml 的 PC2 运控网口")
        hardware.add_argument("--config", type=Path, default=ROOT / "config/arm_controller.yaml")
        hardware.add_argument("--waypoints", type=Path, default=ROOT / "config/waypoints.json")
    motion.add_argument("--gain-scale", type=float, default=.35)
    motion.add_argument("--hold-only", action="store_true")
    motion.add_argument("--hold-s", type=float, default=3., help="仅保持模式的秒数（默认 3）")
    motion.add_argument("--joint", type=int, choices=range(1, 8), default=4)
    motion.add_argument("--step-rad", type=float, default=.03, help="单轴位移，绝对值至多 0.05 rad")
    motion.add_argument("--estop-file", type=Path)
    motion.add_argument("--out", type=Path, default=ROOT / "data/real_check/probe")
    offline.add_argument("directory", type=Path)
    args = p.parse_args(argv)
    try:
        if args.command == "analyze":
            from h2_control.diagnostics import analyze
            analyze(args.directory)
            return
        cfg = load_config(args.config)
        interface = args.interface = control_interface(args.interface)
        arm = ArmKinematics(tcp_link=cfg["tcp_link"])
        initial = np.array(read_waypoints(args.waypoints)["initial_q_rad"])
        if args.command == "status":
            if not status(interface, arm, cfg, initial):
                p.exit(1)
        else:
            probe(args, arm, cfg, initial)
    except (ValueError, OSError, RuntimeError, ImportError, yaml.YAMLError) as exc:
        p.exit(1, f"检查停止 · {exc}\n")
    except KeyboardInterrupt:
        p.exit(130, "检查已停止。\n")


if __name__ == "__main__":
    main()
