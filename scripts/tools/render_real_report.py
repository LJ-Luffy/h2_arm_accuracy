#!/usr/bin/env python3
"""根据实机结果重绘四张定位精度结论图。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

from render_diagrams import ROOT, setup_font

BLUE, ORANGE, GREEN = "#1f5a96", "#c85a17", "#2e7d52"
INK, REFERENCE, GRID = "#17232d", "#5c6268", "#dce1e5"
COLORS = (BLUE, ORANGE, GREEN)
MARKERS = ("o", "s", "^")
IMAGE_NAMES = (
    "09_实机重复定位精度RP分析.png",
    "10_实机18点外参标定与残差.png",
    "11_实机绝对定位精度AP与点间距AD.png",
    "12_实机三阶段总览与误差拆解.png",
)


def figure(title, *, size=(12.8, 6.8)):
    fig = plt.figure(figsize=size)
    fig.suptitle(title, x=.067, y=.965, ha="left", fontsize=23, weight="bold")
    return fig


def reference_line(ax, value=0, **kwargs):
    return ax.axhline(value, color=REFERENCE, linewidth=1, zorder=1, **kwargs)


def trial_axes(fig, grid, rows, names, titles, fields, ylabel, *, symmetric=False):
    """同排三轴共用量程，便于比较不同方向的波动幅度。"""
    handles = []
    first = None
    values = []
    for axis, (title, key) in enumerate(zip(titles, fields)):
        ax = fig.add_subplot(grid[0, 2 * axis:2 * axis + 2], sharey=first)
        if first is None:
            first = ax
            ax.set_ylabel(ylabel)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        reference_line(ax)
        for name, color, marker in zip(names, COLORS, MARKERS):
            visits = sorted((r for r in rows if r["point_id"] == name), key=lambda r: float(r["trial"]))
            series = [float(r[key]) for r in visits]
            values.extend(series)
            line, = ax.plot([float(r["trial"]) for r in visits], series, label=f"{name} 点",
                            color=color, marker=marker, linewidth=1.8, markersize=4.6)
            if axis == 0:
                handles.append(line)
        ax.set(title=title, xlim=(.45, 20.55), xticks=[1, 5, 10, 15, 20])
        if axis == 1:
            ax.set_xlabel("到位次数")
    low, high = min(0, min(values)), max(0, max(values))
    if symmetric:
        extent = max(abs(low), high)
        low, high = -extent, extent
    pad = .065 * (high - low)
    first.set_ylim(low - pad, high + pad)
    first.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .907),
               ncol=3, handlelength=1.65, columnspacing=2.25)


def grouped_bars(ax, names, columns, labels, colors, *, values=False):
    locations = np.arange(len(names))
    width = .73 / len(columns)
    groups = []
    for i, (series, label, color) in enumerate(zip(columns, labels, colors)):
        offset = (i - (len(columns) - 1) / 2) * width
        group = ax.bar(locations + offset, series, width * .92, label=label, color=color, zorder=2)
        groups.append(group)
        if values:
            ax.bar_label(group, fmt="%.2f", padding=4, fontsize=14, fontweight="bold")
    ax.set_xticks(locations, names)
    return groups


def rp_plot(summary, visits):
    points = summary["rp"]["points"]
    names = [r["point_id"] for r in points]
    fig = figure("实机重复定位三轴偏差与编码器对照")
    grid = fig.add_gridspec(2, 6, left=.093, right=.972, top=.790, bottom=.125,
                            height_ratios=(1, .95), wspace=.64, hspace=.82)
    trial_axes(fig, grid, visits, names, ["世界 X 轴（左右）", "世界 Y 轴（竖直）", "世界 Z 轴（前后）"],
               [f"deviation_{axis}_mm" for axis in "xyz"], "相对各点均值（mm）", symmetric=True)
    ax = fig.add_subplot(grid[1, :])
    grouped_bars(ax, names, [[r[key] for r in points] for key in ("rp_mm", "fk_rp_mm")],
                 ["世界系动捕 RP", "胸部系编码器 FK RP"], [BLUE, GREEN], values=True)
    ax.set_ylabel("RP（mm）")
    ax.set_ylim(0, 1.22 * max(r["rp_mm"] for r in points))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2, borderaxespad=0)
    fig.text(.093, .039, "世界系方向为工位近似方向。动捕 RP 使用四球刚体原点。", color=REFERENCE, fontsize=12.5)
    return fig


def calibration_plot(summary):
    calib = summary["calibration"]
    rows = calib["rows"]
    fig = figure("18 点外参标定的逐点残差与方向分布", size=(13.8, 5.6))
    grid = fig.add_gridspec(1, 2, width_ratios=(2.13, 1), left=.067, right=.975,
                            top=.725, bottom=.205, wspace=.24)
    ax = fig.add_subplot(grid[0])
    groups = grouped_bars(ax, [r["point_id"] for r in rows],
                          [[r[key] for r in rows] for key in ("error_mm", "loocv_error_mm")],
                          ["全点拟合残差", "逐点留一残差"], [BLUE, ORANGE])
    lines = [
        ax.axhline(calib["rmse_mm"], color=BLUE, linewidth=1.4, linestyle="--", zorder=3,
                   label=f"拟合 RMSE = {calib['rmse_mm']:.2f} mm"),
        ax.axhline(calib["loocv_rmse_mm"], color=ORANGE, linewidth=1.4, linestyle="--", zorder=3,
                   label=f"留一 RMSE = {calib['loocv_rmse_mm']:.2f} mm"),
    ]
    ax.legend(handles=[*groups, *lines], loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2,
              fontsize=13, borderaxespad=0)
    worst = max(rows, key=lambda r: r["error_mm"])
    i = rows.index(worst)
    ax.annotate(f"{worst['point_id']}  {worst['error_mm']:.2f} / {worst['loocv_error_mm']:.2f} mm",
                xy=(i + .18, worst["loocv_error_mm"]), xytext=(i - .4, 1.16 * calib["loocv_max_error_mm"]),
                ha="center", va="bottom", fontsize=13, weight="bold",
                arrowprops={"arrowstyle": "-", "color": REFERENCE, "linewidth": .9})
    ax.set(ylim=(0, 1.33 * calib["loocv_max_error_mm"]), ylabel="三维位置残差（mm）")
    ax.tick_params(axis="x", labelsize=11.8, labelrotation=45)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

    ax = fig.add_subplot(grid[1])
    # The signed columns in the calibration CSV are in the world frame.
    observed = np.array([r["measured_torso_rb_m"] for r in rows])
    predicted = np.array([r["predicted_torso_rb_m"] for r in rows])
    delta = 1000 * (observed - predicted)
    spread = np.linspace(-.18, .18, len(rows))
    for i, color in enumerate(COLORS):
        ax.scatter(i + spread, delta[:, i], s=34, color=color, alpha=.82, edgecolors="white", linewidths=.4, zorder=3)
    summary_marker = ax.errorbar(range(3), delta.mean(axis=0), yerr=delta.std(axis=0, ddof=1),
                                 fmt="D", markersize=5, capsize=5, color=INK, linewidth=1.7,
                                 label="均值 ± 样本标准差", zorder=4)
    reference_line(ax)
    ax.legend(handles=[summary_marker], loc="lower right", bbox_to_anchor=(1, 1.01),
              fontsize=13, borderaxespad=0)
    ax.set(xlim=(-.48, 2.48), xticks=range(3), xticklabels=["ΔX 前后", "ΔY 左右", "ΔZ 竖直"],
           ylabel="胸部系残差（mm）")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, symmetric=True))
    fig.text(.067, .045, "带符号残差为动捕位置减去编码器 FK 预测位置。", color=REFERENCE, fontsize=12.5)
    return fig


def ap_plot(summary):
    ap = summary["ap"]
    points = ap["points"]
    names = [r["point_id"] for r in points]
    fig = figure("独立三点的绝对定位与点间距误差")
    grid = fig.add_gridspec(2, 6, left=.093, right=.972, top=.790, bottom=.134,
                            height_ratios=(1, .95), wspace=.75, hspace=.88)
    trial_axes(fig, grid, ap["visits"], names, ["胸部 ΔX（前后）", "胸部 ΔY（左右）", "胸部 ΔZ（竖直）"],
               [f"d{axis}_mm" for axis in "xyz"], "相对目标的偏差（mm）")
    ax = fig.add_subplot(grid[1, :3])
    grouped_bars(ax, names, [[r[k] for r in points] for k in ("ap_mm", "residual_ap_after_fk_fit_mm")],
                 ["独立外参 AP", "刚体微调后残余"], [BLUE, GREEN], values=True)
    ax.set(ylabel="AP（mm）", ylim=(0, 1.25 * max(r["ap_mm"] for r in points)))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2, fontsize=13,
              columnspacing=1.0, borderaxespad=0)
    ax = fig.add_subplot(grid[1, 3:])
    distances = ap["distances"]
    amounts = [r["ad_mm"] for r in distances]
    rects = ax.bar([f"{r['point_a']}–{r['point_b']}" for r in distances], amounts,
                   width=.55, color=ORANGE, zorder=2)
    ax.bar_label(rects, labels=[f"{v:+.2f}" for v in amounts], padding=4, fontsize=14, fontweight="bold")
    reference_line(ax)
    ax.set(title="三组点间距误差", ylabel="AD（mm）",
           ylim=(min(0, min(amounts)) * 1.24, max(0, max(amounts)) * 1.24))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    fig.text(.957, .047, "共同平移和转动不会改变点间距。", ha="right", color=REFERENCE, fontsize=12.5)
    return fig


def overview_plot(summary, torque_budget, control_hz):
    rp = summary["rp"]["points"]
    ap = summary["ap"]["points"]
    distances = sorted(summary["ap"]["distances"], key=lambda r: r["abs_ad_mm"])
    smallest, largest = distances[0], distances[-1]
    range_ap = [r["residual_ap_after_fk_fit_mm"] for r in ap]
    worst_rp = max(rp, key=lambda r: r["rp_mm"])
    worst_ap = max(ap, key=lambda r: r["ap_mm"])
    name_pair = lambda row: f"{row['point_a']}–{row['point_b']}"
    rows = [
        ("胸部系编码器 RP", max(r["fk_rp_mm"] for r in rp), GREEN),
        (f"{name_pair(smallest)} 点间距误差", smallest["abs_ad_mm"], REFERENCE),
        ("微调后 AP 最大残余", max(range_ap), GREEN),
        (f"{name_pair(largest)} 点间距误差", largest["abs_ad_mm"], REFERENCE),
        (f"世界系 RP 最大值（{worst_rp['point_id']}）", worst_rp["rp_mm"], BLUE),
        (f"正式 AP 最大值（{worst_ap['point_id']}）", worst_ap["ap_mm"], ORANGE),
    ]
    rows.sort(key=lambda row: row[1])
    fig = figure("三阶段实机误差量级与关节力矩", size=(13.8, 5.6))
    grid = fig.add_gridspec(1, 2, left=.209, right=.974, top=.742, bottom=.225,
                            width_ratios=(1.04, 1), wspace=.28)
    ax = fig.add_subplot(grid[0])
    names, values, colors = zip(*rows)
    rects = ax.barh(names, values, color=colors, height=.58, zorder=2)
    labels = [f"{v:.2f}" if n != "微调后 AP 最大残余" else f"{v:.2f}（{min(range_ap):.2f}–{v:.2f}）"
              for n, v, _ in rows]
    ax.bar_label(rects, labels=labels, padding=5, fontsize=13.5, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=13.2)
    ax.set(title="六项位置误差对照", xlabel="误差（mm）", xlim=(0, 1.20 * max(values)))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))

    ax = fig.add_subplot(grid[1])
    stages = [summary["stages"][key]["max_torque_percent"] for key in ("rp", "calib", "ap")]
    groups = grouped_bars(ax, [f"J{i}" for i in range(1, 8)], stages, ["RP", "标定", "AP"], COLORS)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.012), ncol=3, fontsize=13)
    limit = 100 * torque_budget
    reference_line(ax, limit, linestyle="--")
    ax.text(.99, limit + 1.0, f"{limit:.0f}% 软件力矩预算", transform=ax.get_yaxis_transform(),
            color=REFERENCE, ha="right", va="bottom", fontsize=12.5)
    stage_i, axis_i = np.unravel_index(np.argmax(stages), np.shape(stages))
    bar = groups[stage_i][axis_i]
    height = bar.get_height()
    ax.annotate(f"J{axis_i + 1}  {height:.1f}%", xy=(bar.get_x() + .5 * bar.get_width(), height),
                xytext=(0, 9), textcoords="offset points", ha="center", fontsize=13.5, fontweight="bold")
    ax.set(ylabel="占 URDF 峰值（%）", ylim=(0, 1.20 * max(limit, height)))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))

    totals = summary["totals"]
    coverage = 100 * totals["valid_mocap_frames"] / totals["total_mocap_frames"]
    late = totals["control"]["over_15ms"]
    cycle = "零超周期（15 ms 门槛）" if late == 0 else f"超 15 ms 共 {late} 次"
    fig.text(.5, .059, f"{totals['formal_visits']} 次正式到位   ·   动捕有效帧 {coverage:.3f}%   ·   "
             f"{control_hz:.0f} Hz 控制{cycle}",
             ha="center", weight="bold", color=INK, fontsize=14)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "data/results/real_20261205")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/images")
    args = parser.parse_args()
    summary = json.loads((args.results / "full_summary.json").read_text(encoding="utf-8"))
    config = json.loads((args.raw / "rp/real_run.json").read_text(encoding="utf-8"))
    if config["profile"] != summary["stages"]["rp"]["profile"]:
        raise ValueError("采集配置与三阶段统计来自不同记录")
    with (args.results / "rp/rp_visits.csv").open(encoding="utf-8", newline="") as handle:
        visits = list(csv.DictReader(handle))
    budget = yaml.safe_load((ROOT / "config/arm_controller.yaml").read_text(encoding="utf-8"))["torque_fraction"]
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="h2-report-font-") as temp:
        setup_font(temp)
        plt.rcParams.update({
            "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
            "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": REFERENCE,
            "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
            "grid.linewidth": .75, "axes.titlesize": 16.5, "axes.titleweight": "bold",
            "axes.titlepad": 8, "axes.labelsize": 14, "axes.labelpad": 7, "axes.labelcolor": INK,
            "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 13.5, "ytick.labelsize": 13.5,
            "legend.frameon": False, "legend.fontsize": 14, "text.color": INK,
        })
        figures = (rp_plot(summary, visits), calibration_plot(summary), ap_plot(summary),
                   overview_plot(summary, budget, summary["stages"]["rp"]["control_hz"]))
        for fig, name in zip(figures, IMAGE_NAMES):
            path = args.out / name
            fig.savefig(path, dpi=300)
            plt.close(fig)
            print(path, flush=True)


if __name__ == "__main__":
    main()
