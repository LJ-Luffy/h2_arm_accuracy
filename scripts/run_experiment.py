#!/usr/bin/env python3
"""离线预检、MuJoCo 闭环仿真和 H2 实机实验。"""

import argparse
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2_control.experiment import (
    read_waypoints,
    preflight,
    run_simulation,
    evaluate_pipeline,
    schedule,
    planned_path,
    writer,
)
from h2_control.model import ArmKinematics
from h2_control.controller import DEFAULT_REAL_GAIN_SCALE, load_config, PrecisionController, MODES


def run_real(args, data, cfg):
    from contextlib import ExitStack
    from h2_control.real import RealBackend
    from h2_control.geometry import SafetyGeometry
    from h2_control.experiment import validate_path

    if not args.interface:
        raise ValueError("--interface is required for real mode")
    # Explicit real mode is the user's authorization. No hidden network access on dry-run.
    arm = ArmKinematics(tcp_link=data["tcp_link"])
    geo = SafetyGeometry(arm)
    controller = PrecisionController(args.controller, cfg, arm, args.gain_scale)
    cfg = dict(cfg)
    cfg["startup_gain_scale"] = args.gain_scale
    args.out.mkdir(parents=True, exist_ok=True)
    paths = []
    nominal = np.array(data["initial_q_rad"])
    for stage in ("rp", "calib", "ap"):
        for row, trial in schedule(data[stage], stage):
            target = np.array(row["q_target_rad"])
            path = planned_path(nominal, target, cfg, arm, not args.no_approach)
            paths.append((stage, row, trial, path))
            nominal = target
    # Validate unique nominal legs before hardware enable.
    checked = set()
    for _, _, _, path in paths:
        key = tuple(np.r_[path.segments[0].start, path.segments[-1].end])
        if key not in checked:
            validate_path(path, arm, geo, cfg["soft_margin_deg"], cfg["clearance_m"])
            checked.add(key)
    transfer = []

    def prepare(q):
        path = planned_path(q, np.array(data["initial_q_rad"]), cfg, arm, False)
        validate_path(path, arm, geo, cfg["soft_margin_deg"], cfg["clearance_m"])
        transfer.append(path)

    # SIGINT / SIGTERM unwind the context and execute fade + DisableArmSDK.
    def stop(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    old = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        with (
            RealBackend(args.interface, arm, cfg, prepare) as robot,
            ExitStack() as stack,
        ):
            events = writer(
                stack, args.out / "events.csv", "time_s,stage,point_id,trial,event"
            )
            joints = writer(
                stack, args.out / "joints.csv", "time_s,q1,q2,q3,q4,q5,q6,q7"
            )
            # Unix timestamps; Motive must be synchronized into the same timebase.
            origin = time.time() - time.monotonic()
            period = 1 / cfg["control_hz"]
            for stage, row, trial, path in [("transfer", None, 0, transfer[0]), *paths]:
                start = time.monotonic()
                deadline = start
                arrived = False
                while True:
                    now = time.monotonic()
                    t = now - start
                    if now - deadline > 2 * period:
                        raise TimeoutError("Control-loop overrun")
                    q, dq = robot.observe()
                    qd, vd, _ = path.sample(t)
                    robot.send(controller.update(q, dq, qd, vd, period))
                    joints.writerow([origin + now, *q])
                    if t >= path.duration and not arrived:
                        if row is not None:
                            events.writerow(
                                [
                                    origin + now,
                                    stage,
                                    row["point_id"],
                                    trial,
                                    "initial" if trial == 0 else "arrived",
                                ]
                            )
                        arrived = True
                    if t >= path.duration + 3.5:
                        break
                    deadline += period
                    time.sleep(max(0, deadline - time.monotonic()))
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["sim", "real"], default="sim")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--controller", choices=MODES)
    p.add_argument("--config", type=Path, default=ROOT / "config/arm_controller.yaml")
    p.add_argument("--physics", type=Path, help="覆盖仿真物理配置")
    p.add_argument(
        "--waypoints", type=Path, default=ROOT / "config/waypoints.json"
    )
    p.add_argument("--out", type=Path, default=ROOT / "data/results/arm_experiment")
    p.add_argument("--estop-file", type=Path, help="存在时触发退出的本地急停信号文件")
    p.add_argument("--interface")
    p.add_argument("--gain-scale", type=float, default=DEFAULT_REAL_GAIN_SCALE)
    p.add_argument("--no-approach", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    a = p.parse_args()
    data = read_waypoints(a.waypoints)
    cfg = load_config(a.config)
    a.controller = a.controller or cfg.get("mode", "adaptive_precision")
    if cfg["tcp_link"] != data["tcp_link"]:
        raise ValueError("Controller / waypoint TCP mismatch")
    hand_scale = 1.
    if a.mode == "sim":
        profile = yaml.safe_load((ROOT / "config/sim_physics.yaml").read_text())["perturbed"]
        if a.physics:
            profile.update(yaml.safe_load(a.physics.read_text()).get("perturbed", {}))
        hand_scale = profile["hand_mass_scale"]
    else:
        if not 0 < a.gain_scale <= 1:
            p.error("--gain-scale 须在 (0, 1] 内")
        cfg["velocity"] = (np.asarray(cfg["velocity"]) * a.gain_scale).tolist()
    report = preflight(data, cfg, not a.no_approach, reset_between_stages=a.mode == "sim",
                       hand_mass_scale=hand_scale)
    print(json.dumps(report, indent=2), flush=True)
    if a.dry_run:
        return
    if a.mode == "real":
        cfg["estop_file"] = str(a.estop_file) if a.estop_file else None
        if a.estop_file and a.estop_file.exists():
            raise ValueError("Emergency-stop file already exists")
        run_real(a, data, cfg)
    else:
        run_simulation(
            a.out,
            a.controller,
            controller_config=cfg,
            physics=a.physics,
            waypoints=a.waypoints,
            consistent=not a.no_approach,
        )
        if a.evaluate:
            print(json.dumps(evaluate_pipeline(a.out), indent=2))


if __name__ == "__main__":
    main()
