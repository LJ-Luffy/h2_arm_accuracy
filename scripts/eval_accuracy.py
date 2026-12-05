#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np

from tools.analysis_cli import metadata, parser, run, samples, save_metadata
from h2_accuracy.accuracy import save_accuracy
from h2_accuracy.calibration import load_calibration
from h2_accuracy.kinematics import read_offset


def read_waypoints(path, tcp_link):
    waypoints = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(waypoints, dict) or not isinstance(waypoints.get("ap"), list):
        raise ValueError("点位 JSON 须为包含 ap 列表的对象")
    if waypoints.get("tcp_link", tcp_link) != tcp_link:
        raise ValueError("waypoint TCP link disagrees with offset calibration")
    if any(waypoints.get(key, "torso_link") != "torso_link" for key in ("base_link", "target_frame")):
        raise ValueError("AP target_position_m must be in torso_link")
    for stage in ("rp", "calib", "ap"):
        points = waypoints.get(stage, [])
        if not isinstance(points, list):
            raise ValueError(f"{stage}: 点位须为列表")
        seen = set()
        for point in points:
            if not isinstance(point, dict):
                raise ValueError(f"{stage}: 每个点位须为对象")
            name = point.get("point_id")
            if not isinstance(name, str) or not name.strip() or name in seen:
                raise ValueError(f"{stage}: point_id 须为非空且唯一的字符串")
            seen.add(name)
            position = point.get("target_position_m")
            if position is None and stage != "ap":
                continue
            try:
                values = np.asarray(position, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{stage}/{name}: target_position_m 须为数值数组") from exc
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError(f"{stage}/{name}: target_position_m 须为有限的三维米制位置")
            point["target_position_m"] = values.tolist()
    for previous in waypoints.get("rp", []) + waypoints.get("calib", []):
        old_position = previous.get("target_position_m")
        if old_position is None:
            continue
        for point in waypoints["ap"]:
            if np.allclose(point["target_position_m"], old_position, atol=1e-9, rtol=0):
                raise ValueError(f"AP point {point['point_id']} repeats target {previous['point_id']}")
    return waypoints


def main():
    p = parser("阶段 3：将动捕刚体转换为胸部系 TCP，比较独立目标（默认 3×20）。")
    p.add_argument("--repeats", default=20, type=int, help="每点预期访问次数（默认 20）")
    p.add_argument("--waypoints", required=True, type=Path)
    p.add_argument("--calibration", required=True, type=Path)
    p.add_argument("--offset", required=True, type=Path)
    args = p.parse_args()
    tcp_link, offset = read_offset(args.offset)
    waypoints = read_waypoints(args.waypoints, tcp_link)
    visits = samples(args, "ap")
    record = metadata(args, "ap", visits)
    t = load_calibration(args.calibration, tcp_link, offset, rigid_body=record["rigid_body"])
    summary = save_accuracy(visits, waypoints["ap"], t, offset, args.out, repeats=args.repeats)
    save_metadata(record, args.out)
    for row in summary:
        print(f"{row['point_id']}  AP = {row['ap_mm']:.4f} mm, RP = {row['rp_mm']:.4f} mm")
    print(args.out / "ap_summary.csv")


if __name__ == "__main__":
    run(main)
