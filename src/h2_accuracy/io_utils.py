"""Motive 世界系位姿、右臂反馈与到位事件。所有时间均已对齐到 Take 的秒。"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Mocap:
    time: np.ndarray
    position: np.ndarray
    quaternion: np.ndarray | None
    period_s: float


@dataclass(frozen=True)
class Event:
    time: float
    stage: str
    point_id: str
    trial: int
    event: str


@dataclass
class Visit:
    stage: str
    point_id: str
    trial: int
    position: np.ndarray
    quaternion: np.ndarray | None
    q: np.ndarray | None
    n_frames: int


def _csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return [[v.strip() for v in row] for row in csv.reader(handle)
                if any(v.strip() for v in row)]


def _times(values):
    times = np.asarray(values, dtype=float)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("时间戳必须有限并严格递增，请核对时基和 Take 边界")
    return times


def _numbers(rows, indices):
    # 缺失或无效的数据保留在原时间轴上，按采样窗计算有效覆盖率。
    return np.array([[float(row[i]) if len(row) > i and row[i] else np.nan
                      for i in indices] for row in rows], dtype=float)


def _motive_columns(header, rigid_body):
    # Motive 第 1 行为键值对，随后五层表头：Type,Name,ID,Position/Rotation,Axes。
    meta = {k.lower(): v.lower() for k, v in zip(header[0][::2], header[0][1::2])}
    units = {"m": 1, "mm": .001, "cm": .01,
             "meters": 1, "millimeters": .001, "centimeters": .01}
    if meta.get("length units") not in units:
        raise ValueError("无法识别 Motive Length Units，请按 Meters 导出")
    if meta.get("coordinate space", "global") not in {"global", "world"}:
        raise ValueError("请用世界系（Global/World）导出 Motive 数据")
    axes = header[-1]
    types, names, _, groups = header[-5:-1]
    fields = {}
    current_type = current_name = group = ""
    for i in range(2, len(axes)):
        if i < len(types) and types[i]:
            current_type = types[i]
        if i < len(names) and names[i]:
            current_name = names[i]
        if i < len(groups) and groups[i]:
            group = groups[i].lower()
        if current_type.lower() == "rigid body" and group in {"position", "rotation"}:
            key = (group, axes[i].lower())
            body_fields = fields.setdefault(current_name, {})
            if key in body_fields:
                raise ValueError(f"Motive 列重复，请检查刚体重名或表头：{current_name} {key}")
            body_fields[key] = i
    if rigid_body is None and len(fields) == 1:
        rigid_body = next(iter(fields))
    if rigid_body not in fields:
        raise ValueError(f"请指定要分析的 Motive 刚体，候选为 {list(fields)}")
    cols = fields[rigid_body]
    try:
        pos = [cols["position", axis] for axis in "xyz"]
        quat = None
        if any(group == "rotation" for group, _ in cols):
            if meta.get("rotation type", "quaternion") != "quaternion":
                raise ValueError("请用 Quaternion 导出 Motive 姿态")
            quat = [cols["rotation", axis] for axis in "xyzw"]
    except KeyError as exc:
        raise ValueError(f"刚体导出缺少列 {exc}") from exc
    rate = meta.get("export frame rate") or meta.get("frame rate")
    if rate is not None and (not np.isfinite(float(rate)) or float(rate) <= 0):
        raise ValueError("Motive 导出帧率无效")
    return pos, quat, units[meta["length units"]], 1 / float(rate) if rate else None


def read_mocap(path, rigid_body=None):
    """读取有表头的 Motive Take 或单个刚体的简化 CSV。"""
    rows = _csv_rows(path)
    if not rows:
        raise ValueError(f"空文件：{path}")
    valid_idx = None
    period = None
    if "time_s" in rows[0]:
        fields = rows[0]
        idx_t = fields.index("time_s")
        pos = [fields.index(k) for k in ("x_m", "y_m", "z_m")]
        q_names = ("qx", "qy", "qz", "qw")
        quat = [fields.index(k) for k in q_names] if any(k in fields for k in q_names) else None
        valid_idx = fields.index("tracked") if "tracked" in fields else None
        body_idx = fields.index("rigid_body") if "rigid_body" in fields else None
        rows = rows[1:]
        if body_idx is not None:
            names = {row[body_idx] for row in rows}
            if rigid_body is None and len(names) == 1:
                rigid_body = names.pop()
            if rigid_body is None:
                raise ValueError("请指定简化 CSV 中的 rigid_body")
            rows = [row for row in rows if row[body_idx] == rigid_body]
        scale = 1
    else:
        end = next((i for i, r in enumerate(rows) if len(r) >= 2 and
                    r[0].lower() == "frame" and r[1].lower().startswith("time")), None)
        if end is None or end < 5:
            raise ValueError("Motive CSV 必须启用多行表头，并包含 Frame 与 Time (Seconds)")
        pos, quat, scale, period = _motive_columns(rows[:end + 1], rigid_body)
        idx_t = 1
        rows = rows[end + 1:]
    times = _times([row[idx_t] for row in rows])
    positions = _numbers(rows, pos) * scale
    quaternions = _numbers(rows, quat) if quat is not None else None
    if valid_idx is not None:
        valid = {"true": True, "1": True, "false": False, "0": False, "": False}
        try:
            tracked = np.array([valid[r[valid_idx].lower()] for r in rows], dtype=bool)
        except (IndexError, KeyError) as exc:
            raise ValueError("tracked 列应使用 0/1 或 false/true") from exc
        positions[~tracked] = np.nan
        if quaternions is not None:
            quaternions[~tracked] = np.nan
    if len(times) < 2:
        raise ValueError("动捕帧数不足")
    return Mocap(times, positions, quaternions, period or float(np.median(np.diff(times))))


def _records(path, required):
    rows = _csv_rows(path)
    if not rows or not set(required).issubset(rows[0]) or len(set(rows[0])) != len(rows[0]):
        raise ValueError(f"{path} 表头缺失或重复，请检查 {required}")
    for i, row in enumerate(rows[1:], start=2):
        if len(row) != len(rows[0]):
            raise ValueError(f"{path} 第 {i} 行列数不符")
        yield dict(zip(rows[0], row))


def read_joints(path):
    names = [f"q{i}" for i in range(1, 8)]
    records = list(_records(path, ["time_s", *names]))
    times = _times([r["time_s"] for r in records])
    values = np.array([[float(r[name]) if r[name] else np.nan for name in names]
                       for r in records], dtype=float)
    return times, values


def read_events(path):
    events = []
    seen = set()
    for r in _records(path, ["time_s", "stage", "point_id", "trial", "event"]):
        e = Event(float(r["time_s"]), r["stage"], r["point_id"], int(r["trial"]), r["event"])
        if not e.point_id or e.stage not in {"rp", "calib", "ap"}:
            raise ValueError(f"阶段或点名有误：{e}")
        if e.event not in {"initial", "arrived"} or e.trial < 0 or (e.event == "initial") != (e.trial == 0):
            raise ValueError(f"事件使用 initial/trial=0 或 arrived/trial>=1：{e}")
        key = (e.stage, e.point_id, e.trial)
        if key in seen:
            raise ValueError(f"重复到位记录：{key}")
        seen.add(key)
        events.append(e)
    _times([e.time for e in events])
    return events


def markley_mean(quaternions):
    """等权平均 xyzw，符号相反的四元数代表相同姿态。"""
    qs = np.asarray(quaternions, dtype=float)
    if qs.ndim != 2 or qs.shape[1] != 4 or not len(qs) or not np.isfinite(qs).all():
        raise ValueError("姿态需为非空、有限的 (N,4) xyzw")
    norms = np.linalg.norm(qs, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("遇到零四元数")
    qs = qs / norms[:, None]
    _, vectors = np.linalg.eigh(qs.T @ qs)
    result = vectors[:, -1]
    return -result if result[3] < 0 else result


def _check_coverage(t, start, end, period, label):
    duration = end - start
    expected = duration / period
    if len(t) < max(2, np.ceil(.9 * expected - 1e-6)):
        raise ValueError(f"{label} 有效采样不足 90% 或少于两帧，检查时钟/遮挡并重采")
    gaps = np.diff(np.r_[start, t, end])
    if gaps.max() > max(2 * period, .1 * duration) + 1e-8:
        raise ValueError(f"{label} 采样窗有连续缺口，请检查时间对齐并重采")


def extract_visits(mocap_path, events_path, joints_path=None, *, rigid_body=None,
                   settle_s=2.5, window_s=1.0, stage=None):
    """对 [到位时刻+等待, 到位时刻+等待+窗长) 的有效帧求均值。"""
    if not np.isfinite([settle_s, window_s]).all() or settle_s < 0 or window_s <= 0:
        raise ValueError("等待时间须非负，采样窗须为正")
    data = read_mocap(mocap_path, rigid_body)
    events = read_events(events_path)
    if stage in (None, "rp"):
        rp_events = [e for e in events if e.stage == "rp"]
        if rp_events and (rp_events[0].event != "initial" or
                          sum(e.event == "initial" for e in rp_events) != 1):
            raise ValueError("阶段 1 须先单记一次 initial/trial=0，再记录有效到位")
    joints = read_joints(joints_path) if joints_path is not None else None
    if joints is not None and len(joints[0]) < 2:
        raise ValueError("关节反馈帧数不足")
    joint_period = np.median(np.diff(joints[0])) if joints is not None else None
    visits = []
    for i, e in enumerate(events):
        if e.event == "initial" or stage is not None and e.stage != stage:
            continue
        label = f"{e.stage}/{e.point_id}/{e.trial}"
        start = e.time + settle_s
        end = start + window_s
        if i + 1 < len(events) and end > events[i + 1].time + 1e-8:
            raise ValueError(f"{label} 取窗跨越下一到位事件")
        span = slice(*np.searchsorted(data.time, [start, end]))
        times, pos = data.time[span], data.position[span]
        valid = np.isfinite(pos).all(axis=1)
        rot = data.quaternion[span] if data.quaternion is not None else None
        if rot is not None:
            valid &= np.isfinite(rot).all(axis=1) & (np.linalg.norm(rot, axis=1) > 1e-8)
        _check_coverage(times[valid], start, end, data.period_s, label + " 动捕")
        orientation = markley_mean(rot[valid]) if rot is not None else None
        q = None
        if joints is not None:
            jt, values = joints
            span = slice(*np.searchsorted(jt, [start, end]))
            good = np.isfinite(values[span]).all(axis=1)
            _check_coverage(jt[span][good], start, end, joint_period, label + " 关节")
            q = values[span][good].mean(axis=0)
        visits.append(Visit(e.stage, e.point_id, e.trial, pos[valid].mean(axis=0),
                            orientation, q, int(valid.sum())))
    if not visits:
        raise ValueError(f"未找到可分析的到位事件，stage={stage}")
    return visits
