#!/usr/bin/env python3
"""离线预检、MuJoCo 闭环仿真和 H2 实机实验。"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2_accuracy.io_utils import MAX_SETTLE_S, MIN_SETTLE_S, sampling_window
from h2_control.controller import (
    DEFAULT_REAL_GAIN_SCALE, MODES, PrecisionController, describe_profile, load_config, real_startup_scale, validate_controller_config, validate_gain_scale,
)
from h2_control.experiment import (
    STAGES, evaluate_pipeline, preflight, read_waypoints, run_simulation, schedule, select_waypoints,
)
from h2_control.model import ArmKinematics
from h2_control.real import quick_release_duration
from h2_control.real_session import Leg, checked_path, control_interface, execute_real
from h2_control.trajectory import plan_approach


def run_real(args, data, cfg, stages, repeats):
    arm = ArmKinematics(tcp_link=data["tcp_link"])
    initial = np.array(data["initial_q_rad"])
    dwell = cfg["settle_s"] + cfg["window_s"]

    def make_legs(q, geo, heavy, config, margin):
        start = initial
        transfer = plan_approach(q, initial, config)
        checked_path(transfer, arm, geo, heavy, config, margin)
        legs = [Leg("transfer", "initial", 0, transfer, 1.)]
        checked = set()
        for stage in stages:
            for row, trial in schedule(data[stage], stage, repeats):
                target = np.array(row["q_target_rad"])
                path = plan_approach(start, target, config)
                key = tuple(np.r_[start, target])
                if key not in checked:
                    checked_path(path, arm, geo, heavy, config)
                    checked.add(key)
                legs.append(Leg(stage, row["point_id"], trial, path, dwell))
                start = target
        return legs

    return execute_real(args, arm, cfg, initial, make_legs)


def add_real_arguments(p):
    p.add_argument("--confirm", action="store_true", help="起始位确认之外，每个目标点停留后也需按回车")
    p.add_argument("--no-wait-start", action="store_true", help="实机转入 initial_q 后跳过开场确认，用于自动化")
    p.add_argument("--estop-file", type=Path, help="文件出现时立即就地释放控制权")
    p.add_argument("--interface", help="覆盖 robot_connection.yaml 中的 PC2 运控网口")
    p.add_argument("--gain-scale", type=float, default=DEFAULT_REAL_GAIN_SCALE,
                   help="规划速度和接管初始增益的比例（默认 0.5）；运行增益直接读取控制配置")


def main(argv=None, *, check_stage=None):
    description = __doc__ if check_stage is None else f"H2 实机 {check_stage.upper()} 单次检查。"
    p = argparse.ArgumentParser(description=description)
    if check_stage is None:
        p.add_argument("--mode", choices=["sim", "real"], default="sim")
        p.add_argument("--stage", choices=["demo", *STAGES, "all"], default="all",
                       help="demo 默认按 RP、AP 各走一次。all 运行 RP、标定、AP")
        p.add_argument("--repeats", type=int, help="RP、AP 每点次数（默认 20，demo 默认 1）")
        p.add_argument("--physics", type=Path, help="覆盖仿真物理配置")
        p.add_argument("--no-approach", action="store_true", help=argparse.SUPPRESS)
        p.add_argument("--evaluate", action="store_true", help="导出全阶段仿真的 CSV、分析表和图")
    else:
        p.set_defaults(mode="real", stage=check_stage, repeats=1, evaluate=False, physics=None)
    p.add_argument("--points", nargs="+", help="按点名筛选，每个阶段保持点表顺序")
    p.add_argument("--dry-run", action="store_true", help="仅离线预检，不连接机器人")
    p.add_argument("--profile", help="选择控制配置中的档位")
    p.add_argument("--controller", choices=MODES)
    p.add_argument("--config", type=Path, default=ROOT / "config/arm_controller.yaml")
    p.add_argument("--waypoints", type=Path, default=ROOT / "config/waypoints.json")
    p.add_argument("--dwell-s", type=float, help="临时设置总停留秒数，稳态窗保留在末尾")
    default_out = (ROOT / "data/real_check" / check_stage if check_stage is not None
                   else ROOT / "data/results/arm_experiment")
    p.add_argument("--out", type=Path, default=default_out,
                   help=f"输出目录（默认 {default_out.relative_to(ROOT)}；实机目录非空时自动加时间戳）")
    add_real_arguments(p)
    a = p.parse_args(argv)
    demo = a.stage == "demo"
    repeats = (1 if demo else 20) if a.repeats is None else a.repeats
    if repeats < 1:
        p.error("--repeats 须为正整数")
    if (a.confirm or a.no_wait_start) and a.mode != "real":
        p.error("--confirm 和 --no-wait-start 用于实机运行")
    if a.evaluate and (a.mode != "sim" or a.stage != "all" or a.points or repeats < 2):
        p.error("--evaluate 需要 --mode sim --stage all，至少 2 轮且保留全部点位")
    stages = {"all": STAGES, "demo": ("rp", "ap")}.get(a.stage, (a.stage,))
    try:
        data = select_waypoints(read_waypoints(a.waypoints), stages, a.points)
        stages = tuple(stage for stage in stages if data[stage])
        cfg = load_config(a.config, a.profile)
        try:
            cfg["settle_s"], cfg["window_s"] = sampling_window(cfg, a.dwell_s)
        except ValueError as exc:
            if a.dwell_s is not None:
                raise ValueError(f"--dwell-s 须覆盖固定取窗与 {MIN_SETTLE_S:.1f}–{MAX_SETTLE_S:.1f} s 的等待") from exc
            raise
        a.controller = a.controller or cfg.get("mode", "adaptive_precision")
        if cfg["tcp_link"] != data["tcp_link"]:
            raise ValueError("Controller / waypoint TCP mismatch")
        if cfg.get("profile") == "no_ki" and a.controller not in ("adaptive_precision", "pd_gravity"):
            raise ValueError("no_ki 档需要保留重力前馈")
        print(describe_profile(cfg, PrecisionController(a.controller, cfg)), flush=True)
        hand_scale = 1.2
        if a.mode == "sim":
            profile = yaml.safe_load((ROOT / "config/sim_physics.yaml").read_text())["perturbed"]
            if a.physics:
                overrides = yaml.safe_load(a.physics.read_text())
                profile.update(overrides.get("perturbed", {}))
                profile["hand_mass_scale"] = overrides.get("hand_mass_scale", profile["hand_mass_scale"])
            hand_scale = profile["hand_mass_scale"]
        else:
            a.interface = control_interface(a.interface)
            scale = real_startup_scale(cfg, a.gain_scale)
            validate_controller_config(cfg)
            validate_gain_scale(cfg["max_tracking_error_rad"], "max_tracking_error_rad")
            quick_release_duration(cfg)
            cfg["velocity"] = (np.asarray(cfg["velocity"]) * scale).tolist()
            print(f"PC2 运控网口 {a.interface} | 规划速度和接管初始增益 {scale:.0%} | "
                  "右臂运行增益使用控制配置", flush=True)

        if a.mode == "real" or a.dry_run or a.evaluate:
            report = preflight(data, cfg, reset_between_stages=a.mode == "sim", hand_mass_scale=hand_scale,
                               stages=stages, repeats=repeats, check_optics=a.dry_run)
            if a.dry_run:
                print(json.dumps(report, indent=2), flush=True)
                return
            print(f"离线预检通过，共 {report['unique_paths']} 条不同路径。", flush=True)

        if a.mode == "real":
            run_real(a, data, cfg, stages, repeats)
        else:
            run_simulation(a.out if a.evaluate else None, a.controller, controller_config=cfg,
                           physics=a.physics, waypoints=a.waypoints, point_ids=a.points, stages=stages,
                           repeats=repeats, check_paths=not a.evaluate)
            if a.evaluate:
                print(json.dumps(evaluate_pipeline(a.out, rp_repeats=repeats, ap_repeats=repeats), indent=2))
    except (ValueError, OSError, RuntimeError, ImportError, yaml.YAMLError) as exc:
        p.exit(1, f"运行停止 · {exc}\n")
    except KeyboardInterrupt:
        p.exit(130, "运行已停止。\n")


if __name__ == "__main__":
    main()
