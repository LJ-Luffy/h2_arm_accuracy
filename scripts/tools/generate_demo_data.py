#!/usr/bin/env python3
"""生成仅供离线演练的三次 Take、点表、偏移与已知真值。"""
import argparse
import csv
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from h2_accuracy.kinematics import ArmModel, DEFAULT_URDF
from h2_accuracy.io_utils import sampling_window
from h2_control.experiment import schedule
from analysis_cli import run


def pose(xyz_m, rpy_deg):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    matrix[:3, 3] = xyz_m
    return matrix


def quaternion(transform):
    return Rotation.from_matrix(transform[:3, :3]).as_quat()


def json_file(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def nominal_points(model, count, names, rng):
    waypoints = []
    for name in names:
        q = rng.uniform([-.95, -.72, -.6, .18, -.8, -.42, -.65],
                        [.24, -.04, .6, 1.68, .8, .42, .65])
        target = model.fk(q)
        waypoints.append(dict(point_id=name, trials=count, q_target_rad=q.tolist(),
                              target_position_m=target[:3, 3].tolist(),
                              target_quaternion_xyzw=quaternion(target).tolist()))
    return waypoints


def csv_writer(stack, path, columns):
    stream = stack.enter_context(path.open("w", encoding="utf-8", newline=""))
    writer = csv.writer(stream)
    writer.writerow(columns.split(","))
    return writer


def write_stage(folder, stage, points, model, world_torso, offset, rng, sampling):
    folder.mkdir(parents=True, exist_ok=True)
    repeats = points[0]["trials"]
    visits = schedule(list(range(len(points))), stage, repeats)
    settle, window = sampling
    hz = 20
    dwell = settle + window
    stride = np.ceil(dwell) + 1
    # 每个测试点加入不同的系统偏差，循环引入独立散布。群心真值可解析计算。
    scatter = rng.normal(0, .00045, (len(points), repeats, 3))
    if stage != "calib":
        scatter -= scatter.mean(axis=1, keepdims=True)
    bias_mm = np.zeros((len(points), 3))
    if stage == "ap":
        bias_mm[:] = [[1.5, -.8, .4], [-.5, 1.2, 1.7], [.9, .3, -1.1]]
    if stage == "calib":
        scatter *= .12
    with ExitStack() as stack:
        mocap = csv_writer(stack, folder / "mocap.csv", "time_s,x_m,y_m,z_m,qx,qy,qz,qw")
        joints = csv_writer(stack, folder / "joints.csv", "time_s,q1,q2,q3,q4,q5,q6,q7")
        events = csv_writer(stack, folder / "events.csv", "time_s,stage,point_id,trial,event")
        for k, (i, trial) in enumerate(visits):
            row = points[i]
            q = np.array(row["q_target_rad"])
            tcp = model.fk(q)
            tcp[:3, 3] += scatter[i, trial - 1] + bias_mm[i] * .001
            if stage == "ap":
                # 成对的角度扰动保留 0.7° 群平均误差，同时使安装力臂随试次变化。
                angle_deg = .7 + .35 * (-1) ** trial
                tcp[:3, :3] = tcp[:3, :3] @ Rotation.from_euler("z", angle_deg, degrees=True).as_matrix()
            world_rb = world_torso @ tcp @ offset
            quat = quaternion(world_rb)
            events.writerow([stride * k, stage, row["point_id"], trial, "arrived" if trial else "initial"])
            for frame in range(int(np.ceil(dwell * hz))):
                elapsed = frame / hz
                t = stride * k + elapsed
                transient = max(0., 1. - elapsed / settle)
                wave = np.sin(2 * np.pi * elapsed / window)
                joint_values = q + (.01 * transient + 1e-5 * wave)
                position = world_rb[:3, 3] + np.array([1., -.6, .35]) * (.012 * transient + .00004 * wave)
                mocap.writerow([t, *position, *(quat if frame % 2 else -quat)])
                joints.writerow([t, *joint_values])
    truth = {}
    if stage != "calib":
        for i, row in enumerate(points):
            radii = np.linalg.norm(scatter[i] * 1000, axis=1)
            truth[row["point_id"]] = dict(
                rp_mm=float(np.mean(radii) + 3 * np.std(radii, ddof=1)),
                bias_torso_mm=bias_mm[i].tolist(),
                ap_mm=float(np.linalg.norm(bias_mm[i])))
    return truth


def generate(out, model_path, seed, tcp_link=None):
    model = ArmModel(model_path, tcp_link=tcp_link)
    rng = np.random.default_rng(seed)
    world_torso = pose([.62, -.36, 1.08], [12., -8., 33.])
    offset = pose([.043, -.018, .027], [-9., 7., 24.])
    out.mkdir(parents=True, exist_ok=True)
    points = dict(rp=nominal_points(model, 20, "ABC", rng),
                  calib=nominal_points(model, 1, [f"K{i:02d}" for i in range(1, 19)], rng),
                  ap=nominal_points(model, 20, "DEF", rng))
    json_file(out / "waypoints.json", {"schema_version": 1, "target_frame": "torso_link",
                                      "tcp_link": model.tip_link, **points})
    with (out / "offset.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump({"tcp_link": model.tip_link, "T_tcp_rb": {
            "xyz_m": offset[:3, 3].tolist(), "quat_xyzw": quaternion(offset).tolist()}}, stream)
    settle, window = sampling_window()
    truth = {"synthetic": True, "settle_s": settle, "window_s": window,
             "T_world_torso": world_torso.tolist(), "T_tcp_rb": offset.tolist()}
    for stage, rows in points.items():
        truth[stage] = write_stage(out / stage, stage, rows, model, world_torso, offset, rng, (settle, window))
    json_file(out / "truth.json", truth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="合成数据目录（同名的演练文件将更新）")
    parser.add_argument("--model", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--tcp-link", choices=("right_wrist_yaw_link", "right_hand_link"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed 须为非负整数")
    generate(args.out, args.model, args.seed, args.tcp_link)
    print(f"合成数据和真值已写入 {args.out}")


if __name__ == "__main__":
    run(main)
