"""Motive 世界系位姿、右臂反馈与到位事件。所有时间均已对齐到 Take 的秒。"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


MIN_SETTLE_S = .5
MAX_SETTLE_S = 4.
MAX_WINDOW_S = 2.


def validate_sampling_window(settle_s, window_s):
    if not MIN_SETTLE_S <= settle_s <= MAX_SETTLE_S:
        raise ValueError(f"--settle-s 须在 [{MIN_SETTLE_S:.1f}, {MAX_SETTLE_S:.1f}] s 内")
    if not 0. < window_s <= MAX_WINDOW_S:
        raise ValueError(f"--window-s 须在 (0, {MAX_WINDOW_S:.1f}] s 内")


def sampling_window(config=None, dwell_s=None):
    if config is None:
        path = Path(__file__).resolve().parents[2] / "config/arm_controller.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        window = float(config["window_s"])
        settle = float(config["settle_s"]) if dwell_s is None else round(dwell_s - window, 12)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("控制配置须提供有效的 settle_s 和 window_s") from exc
    validate_sampling_window(settle, window)
    return settle, window


@dataclass
class Mocap:
    time: np.ndarray
    position: np.ndarray
    quaternion: np.ndarray | None
    period_s: float
    rigid_body: str | None = None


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
    rigid_body: str | None = None
    mean_rotation_matrix: np.ndarray | None = None
    joint_samples: np.ndarray | None = None


def _csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return [[v.strip() for v in row] for row in csv.reader(handle)
                if any(v.strip() for v in row)]


def _times(values):
    try:
        times = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("时间戳必须是数字秒，不能缺失") from exc
    with np.errstate(over="ignore", invalid="ignore"):
        intervals = np.diff(times)
    if (not len(times) or not np.isfinite(times).all() or not np.isfinite(intervals).all()
            or np.any(intervals <= 0)):
        raise ValueError("时间戳必须有限并严格递增，请核对时基和 Take 边界")
    return times


def _numbers(rows, indices):
    # 缺失或无效的数据保留在原时间轴上，按采样窗计算有效覆盖率。
    try:
        return np.array([[float(row[i]) if len(row) > i and row[i] else np.nan
                          for i in indices] for row in rows], dtype=float)
    except ValueError as exc:
        raise ValueError("位姿列必须是数字；失跟帧请保留空字段，不要填文字") from exc


def _motive_columns(header, rigid_body):
    # Motive 第 1 行为键值对，随后五层表头：Type,Name,ID,Position/Rotation,Axes。
    meta = {k.lower(): v.lower() for k, v in zip(header[0][::2], header[0][1::2])}
    units = {"m": 1, "mm": .001, "cm": .01}
    for word, scale in (("meter", 1), ("millimeter", .001), ("centimeter", .01)):
        for spelling in (word, word.replace("meter", "metre")):
            units[spelling] = units[spelling + "s"] = scale
    if meta.get("length units") not in units:
        raise ValueError("无法识别 Motive Length Units，请按 Meters 导出")
    if meta.get("coordinate space", "global") not in {"global", "world"}:
        raise ValueError("请用世界系（Global/World）导出 Motive 数据")
    axes, groups = header[-1], header[-2]
    # ID 层有时完全为空；不能在过滤空行后继续按固定五行倒数。
    type_row = next((i for i, row in enumerate(header[:-2])
                     if any(value.lower() == "rigid body" for value in row[2:])), None)
    if type_row is None or type_row + 1 >= len(header) - 2:
        raise ValueError("Motive 表头缺少 Rigid Body 类型或刚体名称层")
    types, names = header[type_row:type_row + 2]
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
            if not current_name:
                raise ValueError("Motive 刚体名称不能为空")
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
    try:
        rate = float(rate) if rate else None
        if rate is not None and (not np.isfinite(rate) or rate <= 0):
            raise ValueError
    except ValueError as exc:
        raise ValueError("Motive 导出帧率必须为正数（可带小数）") from exc
    return pos, quat, units[meta["length units"]], 1 / rate if rate else None, rigid_body


def read_mocap(path, rigid_body=None):
    """读取有表头的 Motive Take 或单个刚体的简化 CSV。"""
    rows = _csv_rows(path)
    if not rows:
        raise ValueError(f"空文件：{path}")
    valid_idx = None
    period = None
    if "time_s" in rows[0]:
        fields = rows[0]
        required = {"time_s", "x_m", "y_m", "z_m"}
        if len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError("简化 CSV 表头缺失或重复：须有 time_s,x_m,y_m,z_m")
        idx_t = fields.index("time_s")
        pos = [fields.index(k) for k in ("x_m", "y_m", "z_m")]
        q_names = ("qx", "qy", "qz", "qw")
        if any(k in fields for k in q_names) and not all(k in fields for k in q_names):
            raise ValueError("简化 CSV 姿态须同时提供 qx,qy,qz,qw，或整体省略")
        quat = [fields.index(k) for k in q_names] if any(k in fields for k in q_names) else None
        valid_idx = fields.index("tracked") if "tracked" in fields else None
        body_idx = fields.index("rigid_body") if "rigid_body" in fields else None
        rows = rows[1:]
        if body_idx is not None:
            if any(len(row) <= body_idx or not row[body_idx] for row in rows):
                raise ValueError("简化 CSV 每行须填写 rigid_body 刚体名")
            names = {row[body_idx] for row in rows}
            if rigid_body is None and len(names) == 1:
                rigid_body = next(iter(names))
            if rigid_body not in names:
                raise ValueError(f"请指定简化 CSV 中的 rigid_body，候选为 {sorted(names)}")
            rows = [row for row in rows if row[body_idx] == rigid_body]
        scale = 1
    else:
        end = next((i for i, r in enumerate(rows) if len(r) >= 2 and
                    r[0].lower() == "frame" and r[1].lower().startswith("time")), None)
        if end is None or end < 4:
            raise ValueError("Motive CSV 必须启用多行表头，并包含 Frame 与 Time (Seconds)")
        pos, quat, scale, period, rigid_body = _motive_columns(rows[:end + 1], rigid_body)
        idx_t = 1
        rows = rows[end + 1:]
    if any(len(row) <= idx_t for row in rows):
        raise ValueError("动捕数据行缺少时间戳列")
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
    return Mocap(times, positions, quaternions, period or float(np.median(np.diff(times))),
                 rigid_body)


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
    try:
        values = np.array([[float(r[name]) if r[name] else np.nan for name in names]
                           for r in records], dtype=float)
    except ValueError as exc:
        raise ValueError("q1…q7 应为弧度数字；缺失反馈请留空") from exc
    return times, values


def read_events(path):
    events = []
    seen = set()
    for r in _records(path, ["time_s", "stage", "point_id", "trial", "event"]):
        try:
            e = Event(float(r["time_s"]), r["stage"], r["point_id"], int(r["trial"]), r["event"])
        except ValueError as exc:
            raise ValueError("事件 time_s 须为数字秒，trial 须为整数") from exc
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


def _unit_quaternions(quaternions):
    qs = np.asarray(quaternions, dtype=float)
    if qs.ndim != 2 or qs.shape[1] != 4 or not len(qs) or not np.isfinite(qs).all():
        raise ValueError("姿态需为非空、有限的 (N,4) xyzw")
    scales = np.max(np.abs(qs), axis=1)
    if np.any(scales == 0):
        raise ValueError("遇到零四元数")
    qs = qs / scales[:, None]
    norms = np.linalg.norm(qs, axis=1)
    if np.any(scales < 1e-8 / norms):
        raise ValueError("遇到零四元数")
    return qs / norms[:, None]


def markley_mean(quaternions):
    """等权平均 xyzw，符号相反的四元数代表相同姿态。"""
    qs = _unit_quaternions(quaternions)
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


def _window_span(times, start, end):
    # 只吸收浮点运算舍入（如 0.1 + 0.2），维持 [start,end) 的物理定义。
    tolerance = 8 * np.finfo(float).eps * max(1., abs(start), abs(end))
    return slice(*np.searchsorted(times, [start - tolerance, end - tolerance]))


def extract_visits(mocap_path, events_path, joints_path=None, *, rigid_body=None,
                   settle_s=None, window_s=None, stage=None):
    """对 [到位时刻+等待, 到位时刻+等待+窗长) 的有效帧求均值。"""
    if settle_s is None or window_s is None:
        default_settle, default_window = sampling_window()
        settle_s = default_settle if settle_s is None else settle_s
        window_s = default_window if window_s is None else window_s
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
        span = _window_span(data.time, start, end)
        times, pos = data.time[span], data.position[span]
        valid = np.isfinite(pos).all(axis=1)
        rot = data.quaternion[span] if data.quaternion is not None else None
        if rot is not None:
            # hypot.reduce 避免巨大但有限的非单位四元数在平方时溢出。
            valid &= np.isfinite(rot).all(axis=1) & (np.hypot.reduce(rot, axis=1) >= 1e-8)
        _check_coverage(times[valid], start, end, data.period_s, label + " 动捕")
        orientation = markley_mean(rot[valid]) if rot is not None else None
        # 平均旋转的矩阵用于逐帧力臂平移的精确均值，本身不必属于 SO(3)。
        mean_rotation = (Rotation.from_quat(_unit_quaternions(rot[valid])).as_matrix().mean(axis=0)
                         if rot is not None else None)
        q = None
        joint_samples = None
        if joints is not None:
            jt, values = joints
            span = _window_span(jt, start, end)
            good = np.isfinite(values[span]).all(axis=1)
            _check_coverage(jt[span][good], start, end, joint_period, label + " 关节")
            joint_samples = values[span][good]
            q = joint_samples.mean(axis=0)
        visits.append(Visit(e.stage, e.point_id, e.trial, pos[valid].mean(axis=0),
                            orientation, q, int(valid.sum()), data.rigid_body,
                            mean_rotation, joint_samples))
    if not visits:
        raise ValueError(f"未找到可分析的到位事件，stage={stage}")
    return visits
