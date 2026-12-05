#!/usr/bin/env python3
"""用 Motive 刚体速度与关节反馈 FK 速度对齐时间。仅处理本地 CSV。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.signal import correlate, correlation_lags, find_peaks, savgol_filter
from scipy.stats import linregress, t as student_t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from h2_accuracy.io_utils import read_events, read_joints, read_mocap
from h2_accuracy.kinematics import read_offset
from h2_control.model import ArmKinematics


def motion_speed(time, position, dt):
    """Interpolate the positions and differentiate with a symmetric 0.16 s filter."""
    time = time - time[0]
    grid = np.arange(0., time[-1] + 1e-8, dt)
    good = np.isfinite(position).all(axis=1)
    width = max(5, round(.16 / dt) | 1)
    if len(grid) < width or good.sum() < width:
        raise ValueError("时序没有足够的有效位姿用于速度对齐")
    src = time[good]
    pos = np.column_stack([np.interp(grid, src, column) for column in position[good].T])
    speed = np.linalg.norm(savgol_filter(pos, width, 2, deriv=1, delta=dt, axis=0), axis=1)
    # Ignore speeds on either side of a tracking gap where the filter reads across it.
    right = np.searchsorted(src, grid).clip(1, len(src) - 1)
    valid = (src[right] - src[right - 1] <= .20) & (grid >= src[0]) & (grid <= src[-1])
    speed[np.convolve(~valid, np.ones(width, dtype=int), mode="same") > 0] = np.nan
    return speed


def correlation_peak(reference, measured, dt, *, minimum_overlap, lag_limits=None):
    """Pearson correlation on the jointly valid overlap at each candidate lag."""
    mask_x, mask_y = np.isfinite(reference).astype(float), np.isfinite(measured).astype(float)
    x, y = np.nan_to_num(reference), np.nan_to_num(measured)

    def corr(a, b):
        return correlate(a, b, mode="full", method="fft")

    lag = correlation_lags(len(x), len(y)) * dt
    overlap = np.maximum(1, np.rint(corr(mask_x, mask_y)))
    sx, sy = corr(x, mask_y), corr(mask_x, y)
    vx = corr(x * x, mask_y) - sx * sx / overlap
    vy = corr(mask_x, y * y) - sy * sy / overlap
    valid = (overlap >= minimum_overlap) & (vx > 1e-9) & (vy > 1e-9)
    if lag_limits is not None:
        valid &= (lag >= lag_limits[0]) & (lag <= lag_limits[1])
    if not valid.any():
        raise ValueError("两条速度序列没有足够的共同运动")
    score = np.full(len(lag), -np.inf)
    score[valid] = np.clip((corr(x, y)[valid] - (sx * sy / overlap)[valid])
                           / np.sqrt(vx[valid] * vy[valid]), -1, 1)
    i = int(np.argmax(score))
    shift = 0.
    if 0 < i < len(lag) - 1 and valid[i - 1:i + 2].all():
        a, b, c = score[i - 1:i + 2]
        if a + c < 2 * b:
            shift = .5 * (a - c) / (a + c - 2 * b)
    other = [j for j in find_peaks(score)[0] if valid[j] and abs(lag[j] - lag[i]) >= 1.]
    runner = max(other, key=score.__getitem__) if other else None
    return dict(delay_s=float(lag[i] + dt * shift), correlation=float(score[i]),
                overlap_samples=int(overlap[i]), alternative_delay_s=None if runner is None else float(lag[runner]),
                alternative_correlation=None if runner is None else float(score[runner]))


def clock_model(reference, measured, dt, *, lag_limits=None, block_s=60.):
    """Fit local lags and choose an affine clock only when it improves held-out lags."""
    peak = correlation_peak(reference, measured, dt,
                            minimum_overlap=.65 * min(np.isfinite(reference).sum(), np.isfinite(measured).sum()),
                            lag_limits=lag_limits)
    if peak["correlation"] < .60:
        raise ValueError(f"速度互相关峰值 {peak['correlation']:.3f} 偏低，请核对 Take、刚体和关节日志")
    fixed = peak["delay_s"]
    if peak["alternative_correlation"] is not None and peak["correlation"] - peak["alternative_correlation"] < .01:
        raise ValueError("速度互相关存在近似等高的周期峰，请提供同一次走位的 --events 以限定覆盖范围")
    begin = max(0, int(np.ceil(-fixed / dt)))
    end = min(len(measured), int(np.floor(len(reference) - fixed / dt)))

    def local(first, last):
        # Crop both signals around the global alignment and allow ±1 s local skew.
        pad = round(1 / dt)
        nominal = round(fixed / dt) + first
        origin = max(0, nominal - pad)
        stop = min(len(reference), nominal + last - first + pad)
        center = (first + last - 1) * dt / 2
        samples = int(last - first)
        expected = (nominal - origin) * dt
        try:
            fit = correlation_peak(reference[origin:stop], measured[first:last], dt,
                                   minimum_overlap=.8 * samples,
                                   lag_limits=(expected - 1., expected + 1.))
        except ValueError:
            return dict(center_mocap_s=center, samples=samples, usable=False)
        delay = fit["delay_s"] + (origin - first) * dt
        return dict(center_mocap_s=center, samples=samples, delay_s=delay,
                    correlation=fit["correlation"], usable=bool(fit["correlation"] >= .60))

    # Use disjoint blocks for regression. The longer endpoint spans are an independent check.
    count = (end - begin) * dt / block_s
    boundaries = np.linspace(begin, end, max(2, round(count) + 1), dtype=int)
    blocks = [local(lo, hi) for lo, hi in zip(boundaries, boundaries[1:])]
    endpoint_width = min(round(300. / dt), (end - begin) // 2)
    first, last = local(begin, begin + endpoint_width), local(end - endpoint_width, end)
    good = [b for b in blocks if b["usable"]]
    x = np.array([b["center_mocap_s"] for b in good])
    y = np.array([b["delay_s"] for b in good])
    intercept, scale = fixed, 1.
    linear = None
    if len(good) >= 4:
        fit = linregress(x, y)
        held_out = []
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            slope, offset = np.polyfit(x[keep], y[keep], 1)
            held_out.append((y[i] - y[keep].mean(), y[i] - (slope * x[i] + offset)))
        fixed_cv, linear_cv = np.sqrt(np.mean(np.square(held_out), axis=0))
        half_ci = student_t.ppf(.975, len(x) - 2) * fit.stderr
        linear = dict(drift_ppm=fit.slope * 1e6, ci95_ppm=[(fit.slope - half_ci) * 1e6,
                                                          (fit.slope + half_ci) * 1e6],
                      constant_cv_rmse_ms=fixed_cv * 1000, affine_cv_rmse_ms=linear_cv * 1000)
        if abs(fit.slope) > half_ci and linear_cv < .9 * fixed_cv:
            intercept, scale = float(fit.intercept), 1 + float(fit.slope)
    residual = y - intercept - (scale - 1) * x
    for block in good:
        block["residual_ms"] = 1000 * (block["delay_s"] - intercept - (scale - 1) * block["center_mocap_s"])
    endpoints = dict(duration_s=endpoint_width * dt, first=first, last=last)
    if first["usable"] and last["usable"]:
        difference = last["delay_s"] - first["delay_s"]
        endpoints.update(lag_difference_ms=difference * 1000,
                         drift_ppm=difference / (last["center_mocap_s"] - first["center_mocap_s"]) * 1e6)
    return dict(model="affine" if scale != 1. else "constant", offset_s=intercept, scale=scale,
                applied_drift_ppm=(scale - 1.) * 1e6, global_peak=peak, local_blocks=blocks,
                first_last=endpoints, affine_fit=linear,
                residual_rmse_ms=float(1000 * np.sqrt(np.mean(residual**2))) if len(good) else None,
                residual_max_abs_ms=float(1000 * max(abs(residual))) if len(good) else None)


def write_aligned(source, destination, motive_origin, robot_origin, model):
    """Keep the original Motive header, row count, and all non-time values."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with source.open(encoding="utf-8", newline="") as src, NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False
        ) as out:
            staged = Path(out.name)
            for line in src:
                out.write(line)
                header = [s.strip().lstrip("\ufeff") for s in next(csv.reader([line]))]
                if "time_s" in header:
                    index = header.index("time_s")
                    motive = False
                    break
                if len(header) > 1 and header[0].lower() == "frame" and header[1].lower().startswith("time"):
                    index, motive = 1, True
                    break
            else:
                raise ValueError("找不到时间列")

            def mapped(value):
                seconds = robot_origin + model["offset_s"] + model["scale"] * (float(value) - motive_origin)
                return f"{seconds:.7f}"

            if motive:
                for line in src:
                    if line.strip():
                        frame, seconds, tail = line.split(",", 2)
                        line = f'{frame},{mapped(seconds.strip().strip(chr(34)))},{tail}'
                    out.write(line)
            else:
                writer = csv.writer(out, lineterminator="\r\n" if line.endswith("\r\n") else "\n")
                for row in csv.reader(src):
                    if row:
                        row[index] = mapped(row[index])
                    writer.writerow(row)
        staged.replace(destination)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mocap", type=Path, required=True)
    parser.add_argument("--joints", type=Path, required=True)
    parser.add_argument("--events", type=Path, help="可选，用完整 Take 的开始和结束事件排除重复周期峰")
    parser.add_argument("--rigid-body")
    parser.add_argument("--offset", type=Path, default=ROOT / "config/mount_and_markers.yaml",
                        help="四球偏移 YAML，用于计算关节 FK 的同一测量点")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="对齐诊断 JSON")
    args = parser.parse_args(argv)
    report = args.report or args.out.with_suffix(".alignment.json")
    inputs = {p.resolve() for p in (args.mocap, args.joints, args.events, args.offset) if p is not None}
    outputs = {args.out.resolve(), report.resolve()}
    if outputs & inputs or len(outputs) != 2:
        parser.error("对齐 CSV 和诊断 JSON 须用各自独立的输出路径")
    try:
        data = read_mocap(args.mocap, args.rigid_body)
        jt, q = read_joints(args.joints)
        link, offset = read_offset(args.offset)
        arm = ArmKinematics(tcp_link=link)
        position = np.full((len(q), 3), np.nan)
        for i in np.flatnonzero(np.isfinite(q).all(axis=1)):
            pose = arm.fk(q[i])
            position[i] = pose[:3, 3] + pose[:3, :3] @ offset[:3, 3]
        dt = .01
        bounds = None
        if args.events:
            events = read_events(args.events)
            if not jt[0] <= events[0].time < events[-1].time <= jt[-1]:
                raise ValueError("到位事件须与关节反馈使用同一时间轴")
            bounds = (events[-1].time - jt[0] - (data.time[-1] - data.time[0]), events[0].time - jt[0])
        fit = clock_model(motion_speed(jt, position, dt), motion_speed(data.time, data.position, dt),
                          dt, lag_limits=bounds)
        fit.update(robot_origin_s=float(jt[0]), mocap_origin_s=float(data.time[0]), resample_hz=1/dt,
                   rigid_body=data.rigid_body, mocap_frames=len(data.time), joint_frames=len(jt),
                   equation="t_robot = robot_origin_s + offset_s + scale * (t_mocap - mocap_origin_s)",
                   fk_offset=str(args.offset), lag_search_bounds_s=bounds)
        diagnostic = json.dumps(fit, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        write_aligned(args.mocap, args.out, data.time[0], jt[0], fit)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(diagnostic, encoding="utf-8")
        print(f"对齐模型 {fit['model']}，速度相关 {fit['global_peak']['correlation']:.4f}，"
              f"偏移 {fit['offset_s']:+.6f} s，校正 {fit['applied_drift_ppm']:+.2f} ppm")
        print(args.out)
        print(report)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
