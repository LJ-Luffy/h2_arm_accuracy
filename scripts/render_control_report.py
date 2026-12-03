#!/usr/bin/env python3
"""Rebuild publication figures and compact evidence from actual benchmark files."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from h2_control.model import ArmKinematics
from h2_control.geometry import SafetyGeometry
from tune_and_benchmark_sim import collect

COLORS = ["#8190A5", "#E0A248", "#477DB5", "#AF6C9D", "#0B9E8B"]
STAGES = {
    "rp": ("#E79832", "重复定位 RP"),
    "calib": ("#397FC1", "外参标定"),
    "ap": ("#C64C78", "绝对定位 AP"),
}


def style():
    path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=path).get_name(),
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#35445A",
            "text.color": "#213247",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#C8D1DD",
            "grid.color": "#E6EBF1",
            "figure.facecolor": "#F7F9FC",
            "axes.facecolor": "white",
            "savefig.facecolor": "#F7F9FC",
        }
    )


def iteration_plot(base, rows, dest):
    fig, axes = plt.subplots(
        2, 2, figsize=(17, 11), gridspec_kw={"hspace": 0.36, "wspace": 0.24}
    )
    fig.subplots_adjust(top=0.86, bottom=0.08, left=0.07, right=0.97)
    fig.suptitle(
        "从演示 PD 到精密到位：五轮 MuJoCo 物理仿真",
        fontsize=23,
        fontweight="bold",
        x=0.07,
        ha="left",
        y=0.967,
    )
    fig.text(
        0.07,
        0.913,
        "共同扰动：Stribeck 静摩擦 · 手部质量 +20% · 3 ms 延迟 · 100 Hz 下发 · 编码器量化与噪声",
        fontsize=13,
        color="#51647C",
    )
    ax = axes[0, 0]
    x = np.arange(5)
    width = 0.31
    for delta, key, label, color in [
        (-width / 2, "rp_max_mm", "RP：A/B/C 最坏值", "#477DB5"),
        (width / 2, "ap_max_mm", "AP：D/E/F 最坏值", "#DF9662"),
    ]:
        values = [r[key] for r in rows]
        bars = ax.bar(x + delta, values, width, label=label, color=color, zorder=3)
        for rect, v in zip(bars, values):
            ax.annotate(
                f"{v:.3f}",
                (rect.get_x() + rect.get_width() / 2, v),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                zorder=10,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3),
            )
    ax.set_yscale("log")
    ax.set_ylim(0.003, 700)
    ax.set_ylabel("误差（mm，对数轴）")
    ax.set_xticks(
        x,
        [
            "Iter 0\n默认 PD",
            "Iter 1\n分轴 PD",
            "Iter 2\n重力前馈",
            "Iter 3\n自适应补偿",
            "Iter 4\n统一进近＋精调",
        ],
    )
    ax.set_title("01  完整三阶段评估：每测试点 20 次", loc="left", pad=15)
    ax.axhline(0.2, color="#0B9E8B", ls="--", lw=1)
    ax.grid(axis="y", alpha=0.8)
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    traces = []
    for i in range(5):
        traces.append(
            np.genfromtxt(base / f"iter{i}/trace.csv", delimiter=",", names=True)
        )
    ax = axes[0, 1]
    for i, t in enumerate(traces):
        use = t["time_after_arrival_s"] >= -0.6
        ax.plot(
            t["time_after_arrival_s"][use],
            np.maximum(t["error_mm"][use], 0.001),
            label=f"Iter {i}",
            color=COLORS[i],
            lw=2,
        )
    ax.set_yscale("log")
    ax.set_ylim(0.003, 300)
    ax.axvspan(2.5, 3.5, color="#0B9E8B", alpha=0.08)
    ax.axhline(0.2, color="#0B9E8B", ls="--", lw=1)
    ax.set(xlabel="相对规划到位时刻（s）", ylabel="D 点 TCP 位置误差（mm）")
    ax.set_title("02  同一个 D 点首次有效到位", loc="left", pad=15)
    ax.grid(alpha=0.6)
    ax.legend(ncol=3, loc="upper right", frameon=False, fontsize=10)
    ax = axes[1, 0]
    for i in (3, 4):
        t = traces[i]
        use = t["time_after_arrival_s"] >= 0
        ax.plot(
            t["time_after_arrival_s"][use],
            t["error_mm"][use] * 1000,
            label=f"Iter {i}",
            color=COLORS[i],
            lw=2,
        )
    ax.axvspan(2.5, 3.5, color="#0B9E8B", alpha=0.08)
    ax.axvline(2.5, color="#7C8999", ls=":", lw=1)
    ax.set(xlabel="相对规划到位时刻（s）", ylabel="TCP 误差（μm）", xlim=(0, 3.5))
    ax.set_title("03  到位末段放大：阴影为统计窗口", loc="left", pad=15)
    ax.legend(frameon=False)
    ax.grid(alpha=0.6)
    ax = axes[1, 1]
    x = np.arange(7)
    for i in range(5):
        report = json.loads((base / f"iter{i}/run.json").read_text())
        ax.plot(
            x,
            np.array(report["peak_fraction"]) * 100,
            "o-",
            color=COLORS[i],
            lw=1.8,
            ms=5,
            label=f"Iter {i}",
        )
    ax.axhline(65, color="#A7AFBA", ls="--", lw=1)
    ax.text(6.05, 66, "软件预算 65%", ha="right", fontsize=9, color="#68768A")
    ax.set_ylim(0, 73)
    ax.set_xticks(x, ["肩 P", "肩 R", "肩 Y", "肘", "腕 R", "腕 P", "腕 Y"])
    ax.set_ylabel("实际峰值 / TAU_MAX（%）")
    ax.set_title("04  所有运动与等待段的力矩裕量", loc="left", pad=15)
    ax.grid(axis="y", alpha=0.6)
    fig.text(
        0.07,
        0.021,
        "仿真验证结果，非实机精度承诺。RP 为群心散布；AP 为目标偏差。重力补偿与扰动估计均只使用含噪编码器反馈。",
        fontsize=10,
        color="#68768A",
    )
    fig.savefig(dest, dpi=220)
    plt.close(fig)


def box_vertices(box):
    c, r, h = box
    v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * h
    return v @ r.T + c


def waypoint_plot(dest):
    data = json.loads((ROOT / "config/waypoints_h2_wuji2.json").read_text())
    arm = ArmKinematics()
    geo = SafetyGeometry(arm)
    candidate = ROOT / "data/processed/design/workspace.npy"
    envelope = (
        np.load(candidate)
        if candidate.exists()
        else np.array([x["target_position_m"] for k in STAGES for x in data[k]])
    )
    fig = plt.figure(figsize=(17, 13))
    fig.subplots_adjust(
        left=0.065, right=0.97, bottom=0.08, top=0.87, hspace=0.28, wspace=0.22
    )
    fig.suptitle(
        "H2 + Wuji Hand 2：三阶段动捕测量点",
        fontsize=24,
        fontweight="bold",
        x=0.065,
        ha="left",
        y=0.966,
    )
    fig.text(
        0.065,
        0.919,
        "统一 TCP：right_wrist_yaw_link  ｜  胸部系：X 向前，Y 向左，Z 向上  ｜  所有坐标单位 m",
        fontsize=13,
        color="#51647C",
    )
    ax3 = fig.add_subplot(221, projection="3d")
    axs = [ax3, fig.add_subplot(222), fig.add_subplot(223), fig.add_subplot(224)]
    projections = [None, (1, 2), (0, 2), (0, 1)]
    # Show upper body / upper thigh reference, avoiding an artificial whole-body workspace claim.
    bodies = [
        b
        for n, b in zip(geo.body_names, geo.static)
        if n in ("torso_link", "head_pitch_link", "head_yaw_link", "pelvis")
    ]
    for ax, proj in zip(axs, projections):
        for b in bodies:
            vertices = box_vertices(b)
            if proj is None:
                hull = ConvexHull(vertices)
                faces = [vertices[s] for s in hull.simplices]
                ax.add_collection3d(
                    Poly3DCollection(
                        faces,
                        facecolor="#94A3B8",
                        edgecolor="#8292A9",
                        linewidth=0.3,
                        alpha=0.10,
                    )
                )
            else:
                pts = vertices[:, proj]
                h = ConvexHull(pts)
                poly = pts[h.vertices]
                ax.fill(
                    poly[:, 0],
                    poly[:, 1],
                    color="#CBD4E0",
                    alpha=0.5,
                    lw=0.6,
                    edgecolor="#8B9AAF",
                )
        if proj is None:
            hull = ConvexHull(envelope)
            ax.add_collection3d(
                Poly3DCollection(
                    envelope[hull.simplices],
                    facecolor="#54B3AA",
                    edgecolor="none",
                    alpha=0.025,
                )
            )
        else:
            pts = envelope[:, proj]
            h = ConvexHull(pts)
            poly = pts[h.vertices]
            ax.fill(
                poly[:, 0],
                poly[:, 1],
                color="#91CECA",
                alpha=0.18,
                lw=0.7,
                edgecolor="#69AAA5",
            )
        for stage, (color, label) in STAGES.items():
            points = np.array([r["target_position_m"] for r in data[stage]])
            sizes = 80 if stage != "calib" else 34
            if proj is None:
                ax.scatter(
                    *points.T,
                    s=sizes,
                    c=color,
                    edgecolors="white",
                    linewidth=0.7,
                    depthshade=False,
                    label=label,
                )

            else:
                ax.scatter(
                    points[:, proj[0]],
                    points[:, proj[1]],
                    s=sizes,
                    c=color,
                    edgecolors="white",
                    linewidth=0.7,
                    zorder=5,
                    label=label,
                )
                for r, p in zip(data[stage], points):
                    if stage != "calib":
                        offsets = {
                            "A": (-12, -16),
                            "B": (9, -9),
                            "C": (7, 5),
                            "D": (6, -15),
                            "E": (-12, 7),
                            "F": (7, 5),
                        }
                        ax.annotate(
                            r["point_id"],
                            p[list(proj)],
                            xytext=offsets[r["point_id"]],
                            textcoords="offset points",
                            color=color,
                            fontsize=12,
                            fontweight="bold",
                            zorder=6,
                        )
        # Representative arm centreline at B, with the shoulder attached to torso.
        q = np.array(data["rp"][1]["q_target_rad"])
        _, p, _ = arm.frames(q)
        line = np.vstack([p, arm.fk(q)[:3, 3]])
        if proj is None:
            ax.plot(*line.T, color="#586B83", lw=2, alpha=0.75)
        else:
            ax.plot(
                line[:, proj[0]],
                line[:, proj[1]],
                color="#586B83",
                lw=1.8,
                alpha=0.6,
                zorder=2,
            )
    ax3.set(
        xlim=(-0.13, 0.63),
        ylim=(-0.73, 0.18),
        zlim=(-0.17, 0.8),
        xlabel="X / 前后",
        ylabel="Y / 左右",
        zlabel="Z / 高度",
    )
    ax3.view_init(elev=22, azim=-58)
    ax3.set_box_aspect((0.76, 0.91, 0.97))
    ax3.set_title("01  立体空间：胸部与右臂参考轮廓", loc="left", pad=12)
    for ax, proj, title in zip(
        axs[1:],
        projections[1:],
        [
            "02  正面 Y–Z：右侧操作区",
            "03  侧面 X–Z：前伸与高度",
            "04  俯视 X–Y：身前与外展",
        ],
    ):
        labels = ["X / 向前（m）", "Y / 向左（m）", "Z / 向上（m）"]
        ax.set_xlabel(labels[proj[0]])
        ax.set_ylabel(labels[proj[1]])
        ax.set_title(title, loc="left", pad=14)
        ax.grid(alpha=0.55)
        ax.set_aspect("equal", adjustable="box")
        if proj == (1, 2):
            ax.set_xlim(-0.73, 0.18)
            ax.set_ylim(-0.17, 0.8)
        if proj == (0, 2):
            ax.set_xlim(-0.15, 0.65)
            ax.set_ylim(-0.17, 0.8)
        if proj == (0, 1):
            ax.set_xlim(-0.15, 0.65)
            ax.set_ylim(-0.73, 0.18)
    for stage in ("rp", "ap"):
        for row in data[stage]:
            x, y, z = proj3d.proj_transform(*row["target_position_m"], ax3.get_proj())
            offsets = {
                "A": (-14, -12),
                "B": (10, -7),
                "C": (-12, 10),
                "D": (11, -8),
                "E": (-12, 9),
                "F": (12, 8),
            }
            ax3.annotate(
                row["point_id"],
                (x, y),
                xytext=offsets[row["point_id"]],
                textcoords="offset points",
                color=STAGES[stage][0],
                fontsize=11,
                fontweight="bold",
                zorder=100,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1),
            )
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.035),
        ncol=3,
        frameon=False,
        fontsize=12,
    )
    fig.text(
        0.065,
        0.014,
        "浅青色为安全候选点的凸包示意；蓝点为 K01–K18（精确编号与坐标见配置点表）。球座来自 STEP，球心座高与相机外参待实测。",
        fontsize=10,
        color="#68768A",
    )
    fig.savefig(dest, dpi=220)
    plt.close(fig)


def evidence(base, rows):
    folder = ROOT / "docs/benchmarks"
    folder.mkdir(exist_ok=True)
    runs = [json.loads((base / f"iter{i}/run.json").read_text()) for i in range(5)]
    hashes = {}
    for p in sorted(
        [
            *(ROOT / "src/h2_control").glob("*.py"),
            ROOT / "src/h2_sim/runtime.py",
            *(ROOT / "config").glob("*sim*.yaml"),
            ROOT / "config/arm_controller.yaml",
            ROOT / "config/waypoints_h2_wuji2.json",
            ROOT / "assets/h2_wuji2/H2_wuji_hand2_rigid.urdf",
        ]
    ):
        hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    report = dict(
        schema_version=1,
        date="2026-12-03",
        evidence="Actual MuJoCo rollouts; 138 evaluated visits per iteration; no target substitution",
        python=platform.python_version(),
        hashes=hashes,
        iterations=rows,
        run_configurations=[
            dict(
                iteration=f"iter{i}",
                physics=r["physics"],
                controller_config=r["controller_config"],
                peak_nm=r["peak_nm"],
                peak_fraction=r["peak_fraction"],
                wall_time_s=r["wall_time_s"],
            )
            for i, r in enumerate(runs)
        ],
    )
    for name in ("search", "robustness", "preflight", "gravity_timing", "environment"):
        if (base / f"{name}.json").exists():
            report[name] = json.loads((base / f"{name}.json").read_text())
    (folder / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    with (folder / "arrival_trace.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["iteration", "time_after_arrival_s", "error_mm", "dx_mm", "dy_mm", "dz_mm"]
        )
        for i in range(5):
            trace = np.genfromtxt(
                base / f"iter{i}/trace.csv", delimiter=",", skip_header=1
            )
            for row in trace[::2]:
                w.writerow([i, *row])
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=ROOT / "data/results/benchmark")
    p.add_argument("--waypoints-only", action="store_true")
    a = p.parse_args()
    style()
    images = ROOT / "docs/images"
    images.mkdir(exist_ok=True)
    waypoint_plot(images / "waypoints_3d_and_views.png")
    if not a.waypoints_only:
        rows = collect(a.base)
        if len(rows) != 5:
            raise ValueError("Need all five completed full-pipeline runs")
        iteration_plot(a.base, rows, images / "sim_controller_iterations.png")
        evidence(a.base, rows)


if __name__ == "__main__":
    main()
