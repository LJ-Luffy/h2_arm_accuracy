"""Shared 100 Hz real-arm execution, landing metrics, and supervised return."""

from dataclasses import dataclass
from contextlib import ExitStack, contextmanager
from datetime import datetime
import errno
from hashlib import sha256
from itertools import count
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import signal
import sys
import termios
import threading
import time

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from h2_accuracy.io_utils import sampling_window
from . import diagnostics
from .controller import PrecisionController, real_gain_scales
from .experiment import STAGES, path_metrics, settling_time, writer
from .geometry import SafetyGeometry
from .model import MODEL, ROOT, TAU_MAX
from .real import RealBackend, check_estop
from .standing import (
    MIN_SUPPORT_MARGIN_M, REAL_MAX_COM_SHIFT_M, REAL_MIN_SUPPORT_FLOOR_M, REAL_SUPPORT_ENTRY_SLACK_M,
    StandingGeometry,
)
from .trajectory import MinimumJerk, plan_approach

FK_COLUMNS = (
    "time_s,stage,point_id,trial,n_frames,fk_dx_mm,fk_dy_mm,fk_dz_mm,fk_position_error_mm,"
    "fk_orientation_error_deg,max_steady_joint_error_deg,settling_s,peak_torque_percent"
).split(",")
RUN_LOG_FILES = ("telemetry.csv", "joints.csv", "events.csv", "fk_errors.csv", "real_run.json")
DISCONNECTED_ERRNOS = (errno.EBADF, errno.EIO, errno.EPIPE)


def new_run_directory(requested):
    """Reserve an empty directory without replacing a previous run, even on a same-second retry."""
    base = Path(requested)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for attempt in count():
        suffix = "" if attempt == 1 else f"_{attempt:02d}"
        out = base if attempt == 0 else base.with_name(f"{base.name}_{stamp}{suffix}")
        out.mkdir(parents=True, exist_ok=True)
        try:
            if any(out.iterdir()):
                continue
            # Exclusive creation also reserves a pre-existing empty directory.
            with (out / "real_run.json").open("x", encoding="utf-8"):
                pass
        except (FileExistsError, FileNotFoundError):
            continue
        return out


def discard_run_without_feedback(out, keep_directory):
    for name in RUN_LOG_FILES:
        (out / name).unlink(missing_ok=True)
    if not keep_directory:
        try:
            out.rmdir()
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.ENOTEMPTY):
                raise


def terminal_message(*args, **kwargs):
    try:
        print(*args, **kwargs)
    except OSError as exc:
        if exc.errno not in DISCONNECTED_ERRNOS:
            raise


def control_interface(interface=None):
    if interface is None:
        connection_path = ROOT / "config/robot_connection.yaml"
        if not connection_path.exists():
            connection_path = ROOT / "config/robot_connection.example.yaml"
        connection = yaml.safe_load(connection_path.read_text(encoding="utf-8"))
        interface = connection["boards"]["pc2"]["control_interface"]
    if not isinstance(interface, str) or not interface.strip():
        raise ValueError("请设置 PC2 运控网口或用 --interface 指定")
    return interface


def real_geometry(arm, held, reference_q=None):
    return (SafetyGeometry(arm, held_positions=held, reference_q=reference_q),
            StandingGeometry(arm, 1.2, held_positions=held, reference_q=reference_q))


def checked_path(path, arm, geo, heavy, cfg, margin=None):
    limit = cfg["soft_margin_deg"] if margin is None else margin
    return path_metrics(path, arm, geo, limit, cfg["clearance_m"], heavy,
                        max_com_shift_m=cfg["max_com_shift_m"], min_support_margin_m=cfg["min_support_margin_m"])


@dataclass(frozen=True)
class Leg:
    stage: str
    point_id: str
    trial: int
    path: MinimumJerk
    dwell_s: float

    @property
    def label(self):
        return self.stage, self.point_id, self.trial


class RequestedStop(Exception):
    """A first operator stop. Maintain control while returning."""


class ImmediateRelease(RuntimeError):
    """A second operator stop or other condition that forbids return motion."""


class StopRequest:
    def __init__(self):
        self.count = 0

    def request(self, *_):
        self.count += 1

    def request_gracefully(self, *_):
        if not self.count:
            self.count = 1

    def check(self, returning=False):
        if self.count >= 2:
            raise ImmediateRelease("再次收到停止请求，原地释放手臂控制")
        if self.count and not returning:
            raise RequestedStop


@contextmanager
def stop_signals(stop):
    previous = {}
    try:
        for signum, handler in ((signal.SIGINT, stop.request), (signal.SIGTERM, stop.request),
                                (signal.SIGHUP, stop.request_gracefully)):
            previous[signum] = signal.signal(signum, handler)
        yield
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


class Confirmation:
    """Poll an unbuffered stdin fd while the control loop keeps ticking."""

    def __init__(self, stream):
        self.fd = stream.fileno()

    def __enter__(self):
        self.blocking = os.get_blocking(self.fd)
        os.set_blocking(self.fd, False)
        return self

    def __exit__(self, *_):
        try:
            os.set_blocking(self.fd, self.blocking)
        except OSError as exc:
            if exc.errno not in DISCONNECTED_ERRNOS:
                raise

    def begin(self):
        self.buffer = b""
        if os.isatty(self.fd):
            try:
                termios.tcflush(self.fd, termios.TCIFLUSH)
            except termios.error as exc:
                if exc.args[0] not in DISCONNECTED_ERRNOS:
                    raise
        else:
            self.read_bytes()  # Discard input typed before this point's prompt.

    def read_bytes(self):
        try:
            return os.read(self.fd, 4096)
        except BlockingIOError:
            return None
        except OSError as exc:
            if exc.errno in DISCONNECTED_ERRNOS:
                return b""
            raise

    def poll(self):
        chunk = self.read_bytes()
        if chunk == b"":
            return "q"  # Terminal disconnected.
        if chunk is not None:
            self.buffer += chunk
        line, newline, tail = self.buffer.partition(b"\n")
        if not newline:
            self.buffer = self.buffer[-4096:]
            return None
        self.buffer = tail
        answer = line.strip().lower()
        if answer in (b"q", b""):
            return answer.decode()
        terminal_message("按回车继续，输入 q 安全归位。", flush=True)
        return None


class TelemetryLog:
    def __init__(self, stack, folder):
        self.origin = time.time() - time.monotonic()
        self.telemetry = writer(stack, folder / "telemetry.csv", diagnostics.TELEMETRY_COLUMNS)
        self.joints = writer(stack, folder / "joints.csv", "time_s,q1,q2,q3,q4,q5,q6,q7")
        self.events = writer(stack, folder / "events.csv", "time_s,stage,point_id,trial,event")
        self.fk = writer(stack, folder / "fk_errors.csv", ",".join(FK_COLUMNS))
        self.lock = threading.Lock()
        self.last_time = -np.inf
        self.frames_written = 0

    def sample(self, now, label, phase, feedback, qd, vd, ff):
        with self.lock:
            stamp = self.origin + now
            if stamp <= self.last_time:
                return  # A watchdog release may overtake the final control-loop sample.
            self.last_time = stamp
            self.telemetry.writerow([stamp, *label, phase, *feedback.q, *feedback.dq,
                                    *qd, *vd, *ff, *feedback.tau_est])
            self.frames_written += 1
            self.joints.writerow([stamp, *feedback.q])

    def ramp(self, now, phase, feedback, command):
        self.sample(now, ("session", "-", 0), phase, feedback, command.q, command.dq, command.tau)

    def arrived(self, now, label):
        self.events.writerow([self.origin + now, *label, "initial" if label[2] == 0 else "arrived"])

    def result(self, row):
        self.fk.writerow([row[k] for k in FK_COLUMNS])


@dataclass
class Brake:
    start: np.ndarray
    velocity: np.ndarray
    duration: float

    @property
    def end(self):
        return self.start + self.velocity * self.duration / 2

    def sample(self, t):
        u = np.clip(t / self.duration, 0., 1.)
        return (self.start + self.duration * self.velocity * (u - u**3 + .5 * u**4),
                self.velocity * (1 - 3 * u**2 + 2 * u**3),
                self.velocity * (-6 * u + 6 * u**2) / self.duration)


def stopping_path(path, elapsed, acceleration):
    """Stay on the already checked joint chord, including when braking near its end."""
    q, velocity, _ = path.sample(elapsed)
    duration = max(.35, float(np.max(1.5 * abs(velocity) / acceleration)))
    brake = Brake(q, velocity, duration)
    if np.any((brake.end - path.end) * velocity > 1e-12):
        return path, elapsed
    return brake, 0.


def plan_return(current, home, initial, arm, geo, heavy, cfg, margin):
    slow = {**cfg, "velocity": np.minimum(cfg["velocity"], .12),
            "acceleration": np.minimum(cfg["acceleration"], .30)}

    def route(destinations):
        paths = [plan_approach(a, b, slow) for a, b in zip([current, *destinations], destinations)]
        for path in paths:
            checked_path(path, arm, geo, heavy, cfg, margin)
        return paths

    try:
        return route([home])
    except ValueError as direct:
        try:
            return route([initial, home])
        except ValueError as via:
            raise ImmediateRelease(f"归位直连和经起始位均未通过预检（{direct}；{via}）") from via


class RealLoop:
    def __init__(self, robot, controller, log, geo, heavy, cfg, stop):
        self.robot, self.controller, self.log = robot, controller, log
        self.geo, self.heavy, self.cfg, self.stop = geo, heavy, cfg, stop
        self.period = 1 / cfg["control_hz"]
        self.deadline = robot.last_write + self.period
        self.settle, _ = sampling_window(cfg)
        self.last_q = robot.q_home
        self.last_motion = None
        self.returning = False

    def tick(self):
        time.sleep(max(0., self.deadline - time.monotonic()))
        self.stop.check(self.returning)
        check_estop(self.cfg)
        now = time.monotonic()
        if now - self.deadline > 2 * self.period:
            raise TimeoutError("Control-loop overrun")
        return now

    def send(self, now, label, phase, qd, vd):
        feedback = self.robot.feedback()
        if np.max(abs(qd - feedback.q)) > self.cfg["max_tracking_error_rad"]:
            raise RuntimeError("Reference tracking error")
        frames = self.controller.model.frames(feedback.q)[0]
        for load in (self.geo.standing, self.heavy):
            _, _, shift, support = load.metrics(feedback.q, frames)
            if shift >= self.cfg["max_com_shift_m"] or support < self.cfg["min_support_margin_m"]:
                raise RuntimeError(f"Measured whole-body CoM outside standing bounds: shift {shift * 1000:.2f} mm, "
                                   f"support {support * 1000:.2f} mm")
        if self.geo.clearance(feedback.q, frames) < self.cfg["clearance_m"]:
            raise RuntimeError("Measured arm clearance below the configured minimum")
        command = self.controller.update(feedback.q, feedback.dq, qd, vd, self.period)
        self.stop.check(self.returning)
        self.robot.send(command, feedback)
        self.last_q = qd.copy()
        self.deadline += self.period
        self.log.sample(now, label, phase, feedback, qd, vd, command.tau)
        return feedback

    def visit(self, leg, *, path_offset=0., phase_override=None):
        path = leg.path
        start = arrival = None
        peak = np.zeros(7)
        times, errors, positions, angles, joints = [], [], [], [], []
        measured_point = leg.stage in STAGES
        target = self.controller.model.fk(path.end) if measured_point else None
        duration = path.duration if not np.array_equal(path.start, path.end) else 0.
        while True:
            now = self.tick()
            if start is None:
                start = now
            t = now - start + path_offset
            if arrival is not None and now - arrival >= leg.dwell_s - 1e-8:
                break
            if arrival is None and t >= duration - 1e-8:
                arrival = now
                if measured_point:
                    self.log.arrived(now, leg.label)
            in_window = measured_point and arrival is not None and now - arrival >= self.settle - 1e-8
            phase = "move" if arrival is None else ("window" if in_window else "hold")
            qd, vd, _ = path.sample(t) if arrival is None else (path.end, np.zeros(7), None)
            feedback = self.send(now, leg.label, phase_override or phase, qd, vd)
            self.last_motion = (path, t) if arrival is None else None
            peak = np.maximum(peak, abs(feedback.tau_est))
            if measured_point and arrival is not None:
                elapsed = now - arrival
                tcp = self.controller.model.fk(feedback.q)
                delta_mm = (tcp[:3, 3] - target[:3, 3]) * 1000
                times.append(elapsed)
                errors.append(np.linalg.norm(delta_mm))
                if in_window:
                    positions.append(delta_mm)
                    angles.append(Rotation.from_matrix(target[:3, :3].T @ tcp[:3, :3]).magnitude())
                    joints.append(np.max(abs(feedback.q - path.end)))
        if not measured_point:
            return None
        if not positions:
            raise RuntimeError(f"{leg.point_id}: 稳态窗无反馈")
        return dict(
            time_s=self.log.origin + arrival, stage=leg.stage, point_id=leg.point_id, trial=leg.trial,
            n_frames=len(positions), **dict(zip(("fk_dx_mm", "fk_dy_mm", "fk_dz_mm"), np.mean(positions, axis=0))),
            fk_position_error_mm=float(np.mean(np.linalg.norm(positions, axis=1))),
            fk_orientation_error_deg=float(np.rad2deg(np.mean(angles))),
            max_steady_joint_error_deg=float(np.rad2deg(max(joints))),
            settling_s=settling_time(np.asarray(times), np.asarray(errors), diagnostics.TCP_BAND_MM),
            peak_torque_percent=float(np.max(peak / TAU_MAX) * 100),
        )

    def confirm(self, confirmation, leg, *, start=False):
        phase = "wait_start" if start else "confirm"
        target = leg.path.end
        zeros = np.zeros(7)
        if start:
            until = time.monotonic() + self.settle
            while not self.stationary_at(self.robot.feedback(), target):
                now = self.tick()
                if now >= until:
                    raise RuntimeError("起始位反馈未稳定，原地释放手臂控制")
                self.send(now, leg.label, "hold", target, zeros)
            prompt = ("已到达起始位 initial_q。确认周围安全及动捕就绪后，按回车开始自动执行后续目标点"
                      "（输入 q 或按 Ctrl+C 安全归位）。")
        else:
            prompt = f"{leg.stage.upper()} / {leg.point_id} 已完成。按回车继续，输入 q 安全归位。"
        confirmation.begin()
        terminal_message(prompt, flush=True)
        while True:
            self.send(self.tick(), leg.label, phase, target, zeros)
            answer = confirmation.poll()
            if answer == "":
                return
            if answer == "q":
                self.stop.request_gracefully()
                raise RequestedStop

    def return_home(self, initial):
        self.returning = True
        self.stop.check(returning=True)
        check_estop(self.cfg)
        if self.last_motion is not None:
            path, elapsed = self.last_motion
            brake, offset = stopping_path(path, elapsed, np.asarray(self.cfg["acceleration"]))
            self.visit(Leg("return", "brake", 0, brake, .1), path_offset=offset, phase_override="brake")
        self.robot.guard.margin_deg = self.robot.entry_margin_deg
        start = self.last_q.copy()
        home = self.robot.q_home
        if not np.array_equal(start, home):
            check_until = time.monotonic() + self.settle
            while not self.stationary_at(self.robot.feedback(), start):
                now = self.tick()
                if now >= check_until:
                    raise ImmediateRelease("刹停后反馈未稳定，原地释放手臂控制")
                self.send(now, ("return", "brake_hold", 0), "hold", start, np.zeros(7))
            self.execute_return(start, home, initial)
        if not self.stationary_at(self.robot.feedback(), home):
            raise ImmediateRelease("回位后反馈未稳定，原地释放手臂控制")

    @staticmethod
    def stationary_at(feedback, target):
        return np.max(abs(feedback.q - target)) <= .01 and np.max(abs(feedback.dq)) <= .05

    def execute_return(self, start, home, initial):
        # Keep publishing position holds while the geometry worker checks the route.
        result = SimpleQueue()

        def compute():
            try:
                result.put(plan_return(start, home, initial, self.controller.model, self.geo, self.heavy,
                                       self.cfg, self.robot.entry_margin_deg))
            except Exception as exc:
                result.put(exc)

        threading.Thread(target=compute, daemon=True).start()
        while True:
            try:
                paths = result.get_nowait()
                break
            except Empty:
                self.send(self.tick(), ("return", "preflight", 0), "hold", start, np.zeros(7))
        if isinstance(paths, Exception):
            raise paths
        for i, path in enumerate(paths, 1):
            self.visit(Leg("return", "home" if i == len(paths) else "initial", i, path, self.settle))


def print_fk(row):
    stage, point, trial = (row[key] for key in ("stage", "point_id", "trial"))
    xyz = "/".join(f"{row[f'fk_d{axis}_mm']:+.3f}" for axis in "xyz")
    seconds = row["settling_s"]
    settling = "未进入误差带" if seconds is None else f"{seconds:.2f} s"
    terminal_message(f"[{stage.upper()} / {point} / {trial}] FK 跟踪误差（平均距离）{row['fk_position_error_mm']:.3f} mm "
                     f"(ΔX/Y/Z {xyz} mm) | 姿态 {row['fk_orientation_error_deg']:.3f}° | "
                     f"最大关节误差 {row['max_steady_joint_error_deg']:.3f}° | "
                     f"收敛 {settling} | 峰值力矩 {row['peak_torque_percent']:.1f}%", flush=True)


def print_fk_summary(rows):
    groups = {}
    for row in rows:
        if row["trial"] > 0:
            groups.setdefault((row["stage"], row["point_id"]), []).append(row)
    if not groups:
        return
    terminal_message("\n逐点 FK 误差汇总（关节反馈估计，实际空间精度由动捕测量）")
    terminal_message("阶段    点位   次数   位置平均/最大 mm    姿态最大 °   关节最大 °   收敛最慢 s   力矩峰值 %")
    valid = []
    for (stage, point), group in groups.items():
        valid.extend(group)
        pos = [r["fk_position_error_mm"] for r in group]
        orient = max(r["fk_orientation_error_deg"] for r in group)
        joint = max(r["max_steady_joint_error_deg"] for r in group)
        seconds = [r["settling_s"] for r in group]
        settling = "未收敛" if None in seconds else f"{max(seconds):.2f}"
        torque = max(r["peak_torque_percent"] for r in group)
        terminal_message(f"{stage.upper():<7} {point:<6} {len(group):>3}    {np.mean(pos):>8.3f}/{max(pos):<8.3f} "
                         f"{orient:>10.3f} {joint:>12.3f} {settling:>12} {torque:>11.1f}")
    positions = [row["fk_position_error_mm"] for row in valid]
    terminal_message(f"合计 {len(valid)} 次 | FK 位置最大/平均 {max(positions):.3f}/{np.mean(positions):.3f} mm | "
                     f"FK 姿态最大 {max(r['fk_orientation_error_deg'] for r in valid):.3f}° | "
                     f"峰值力矩 {max(r['peak_torque_percent'] for r in valid):.1f}%", flush=True)


def execute_real(args, arm, cfg, initial, make_legs):
    """Prepare against measured held joints before enabling, then own the full SDK session."""
    if cfg["control_hz"] != 100:
        raise ValueError("实机控制配置须使用 100 Hz")
    gain_scale, position_scale, damping_scale, integral_scale = real_gain_scales(cfg, args.gain_scale)
    cfg = {**cfg, "startup_gain_scale": gain_scale, "estop_file": args.estop_file}
    check_estop(cfg)
    controller = PrecisionController(args.controller, cfg, arm, gain_scale, position_scale=position_scale,
                                     damping_scale=damping_scale, integral_scale=integral_scale)
    settle, window = sampling_window(cfg)
    wait_start = not getattr(args, "no_wait_start", False)
    confirm_points = getattr(args, "confirm", False)
    requested = Path(args.out)
    keep_directory = requested.is_dir()
    stop = StopRequest()
    setup = {}
    out = log = None

    def prepare(q, held):
        nonlocal out, log
        geo, heavy = real_geometry(arm, held, reference_q=q)
        entry_support = min(geo.standing.metrics(q)[3], heavy.metrics(q)[3])
        if entry_support < REAL_MIN_SUPPORT_FLOOR_M:
            raise RuntimeError(f"Takeover support margin {entry_support * 1000:.2f} mm below "
                               f"{REAL_MIN_SUPPORT_FLOOR_M * 1000:g} mm")
        cfg["max_com_shift_m"] = REAL_MAX_COM_SHIFT_M
        cfg["min_support_margin_m"] = min(MIN_SUPPORT_MARGIN_M, entry_support - REAL_SUPPORT_ENTRY_SLACK_M)
        margin = min(cfg["soft_margin_deg"], arm.limit_margin_deg(q))
        legs = make_legs(q, geo, heavy, cfg, margin)
        if wait_start and (not legs or legs[0].label != ("transfer", "initial", 0)):
            raise ValueError("实机起始确认需要先转入 initial_q")
        setup.update(geo=geo, heavy=heavy, legs=legs)
        metadata = dict(controller=args.controller, gain_scale=gain_scale, control_hz=cfg["control_hz"],
                        position_scale=position_scale, damping_scale=damping_scale,
                        integral_gain_scale=np.asarray(cfg.get("real_integral_gain_scale", 1.)).tolist(),
                        integral_during_motion=True,
                        kp=controller.kp.tolist(), kd=controller.kd.tolist(), ki=controller.ki.tolist(),
                        velocity_rad_s=np.asarray(cfg["velocity"]).tolist(),
                        acceleration_rad_s2=np.asarray(cfg["acceleration"]).tolist(),
                        settle_s=settle, window_s=window, dwell_s=settle + window, q_home_rad=q.tolist(),
                        wait_start=wait_start, confirm_points=confirm_points,
                        entry_support_margin_m=entry_support, max_com_shift_m=cfg["max_com_shift_m"],
                        min_support_margin_m=cfg["min_support_margin_m"],
                        arm_model_sha256=sha256(MODEL.read_bytes()).hexdigest())
        out = new_run_directory(requested)
        log = TelemetryLog(stack, out)
        (out / "real_run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        terminal_message(f"本次日志目录：{out}", flush=True)

    rows = []
    try:
        with stop_signals(stop), ExitStack() as stack:
            confirmation = stack.enter_context(Confirmation(sys.stdin)) if wait_start or confirm_points else None
            if not confirm_points:
                terminal_message(f"每点停留 {settle + window:g} s 后自动继续，Ctrl+C 刹停并归位。", flush=True)
            with RealBackend(args.interface, arm, cfg, prepare, lambda *sample: log.ramp(*sample),
                             lambda: stop.count, running_gains=(controller.kp, controller.kd)) as robot:
                legs = setup["legs"]
                controller.last_ff = robot.last_command.tau.copy()
                loop = RealLoop(robot, controller, log, setup["geo"], setup["heavy"], cfg, stop)
                try:
                    for i, leg in enumerate(legs):
                        if leg.stage in STAGES:
                            robot.guard.margin_deg = cfg["soft_margin_deg"]
                        row = loop.visit(leg)
                        if wait_start and i == 0:
                            loop.confirm(confirmation, leg, start=True)
                        if row is not None:
                            rows.append(row)
                            log.result(row)
                            print_fk(row)
                            if confirm_points:
                                loop.confirm(confirmation, leg)
                except RequestedStop:
                    terminal_message("收到停止请求，正在安全归位到接管前姿态（再次按 Ctrl+C 立即原地释放）", flush=True)
                else:
                    terminal_message("走位完成，正在安全归位到接管前姿态（按两次 Ctrl+C 立即原地释放）", flush=True)
                loop.return_home(initial)
    finally:
        print_fk_summary(rows)
        # The SDK has been released and the telemetry files are closed.
        if log is not None and log.frames_written:
            args.out = out
            try:
                diagnostics.analyze(out)
            except Exception as exc:
                terminal_message(f"调参报告生成失败 · {exc}", file=sys.stderr, flush=True)
            else:
                terminal_message(f"调参报告已保存至 {out / diagnostics.REPORT_FILENAME}", flush=True)
        elif out is not None:
            try:
                discard_run_without_feedback(out, keep_directory and out == requested)
            except OSError as exc:
                terminal_message(f"空日志目录清理失败 · {exc}", file=sys.stderr, flush=True)
    return rows
