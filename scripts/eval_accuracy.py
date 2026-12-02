#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np

from _analysis_cli import parser, samples
from h2_accuracy.accuracy import save_accuracy
from h2_accuracy.calibration import load_calibration
from h2_accuracy.kinematics import read_offset


def main():
    p = parser("阶段 3：将动捕刚体转换为胸部系 TCP，比较独立目标（3×20）。")
    p.add_argument("--waypoints", required=True, type=Path)
    p.add_argument("--calibration", required=True, type=Path)
    p.add_argument("--offset", required=True, type=Path)
    args = p.parse_args()
    tcp_link, offset = read_offset(args.offset)
    t = load_calibration(args.calibration, tcp_link, offset, rigid_body=args.rigid_body)
    waypoints = json.loads(args.waypoints.read_text(encoding="utf-8"))
    if waypoints.get("tcp_link", tcp_link) != tcp_link:
        raise ValueError("waypoint TCP link disagrees with offset calibration")
    if waypoints.get("target_frame", "torso_link") != "torso_link":
        raise ValueError("AP target_position_m must be in torso_link")
    for previous in waypoints.get("rp", []) + waypoints.get("calib", []):
        old_position = previous.get("target_position_m")
        if old_position is None:
            continue
        for point in waypoints["ap"]:
            position = point["target_position_m"]
            if position is not None and np.allclose(position, old_position, atol=1e-9, rtol=0):
                raise ValueError(f"AP point {point['point_id']} repeats target {previous['point_id']}")
    summary = save_accuracy(samples(args, "ap"), waypoints["ap"], t, offset, args.out)
    for row in summary:
        print(f"{row['point_id']}  AP = {row['ap_mm']:.4f} mm, RP = {row['rp_mm']:.4f} mm")
    print(args.out / "ap_summary.csv")


if __name__ == "__main__":
    main()
