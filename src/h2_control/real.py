"""H2 DDS transport. Imports the optional Unitree SDK only when connecting.

Software limits are supplementary: the five-field interface does not expose a
firmware torque clamp. Require the robot's physical emergency stop and firmware
protections. Never use mocap truth to drive the controller.
"""

from dataclasses import dataclass
from numbers import Real
from pathlib import Path
import threading
import time
import numpy as np
from .model import TAU_MAX, vector
from .controller import Command, DEFAULT_REAL_GAIN_SCALE, torque_budget, validate_gain_scale


def check_reference_tracking(reference, measured, limit_rad):
    error = float(np.max(abs(reference - measured)))
    if error > limit_rad:
        raise RuntimeError(f"Reference tracking error: {error:.4f} rad > {limit_rad:g} rad")


def quick_release_duration(config):
    duration = config.get("quick_release_s", 1.)
    normal = config["weight_ramp_s"]
    if isinstance(normal, bool) or not isinstance(normal, Real) or not np.isfinite(normal) or normal <= 0:
        raise ValueError("weight_ramp_s must be positive and finite")
    if (isinstance(duration, bool) or not isinstance(duration, Real) or not np.isfinite(duration)
            or not 0 < duration <= normal):
        raise ValueError("quick_release_s must be positive and <= weight_ramp_s")
    return float(duration)


class CommandGuard:
    def __init__(self, model, config):
        self.model = model
        self.c = config
        self.previous = None
        self.margin_deg = config["soft_margin_deg"]
        self.torque_limit = torque_budget(config["torque_fraction"]) + 1e-9
        self.tracking_limit_rad = validate_gain_scale(config["max_tracking_error_rad"], "max_tracking_error_rad")

    def check(self, command, q, dq=None):
        q = vector(q)
        a = [vector(v) for v in command.as_tuple()]
        qd, vd, kp, kd, ff = a
        c = self.c
        margin = np.deg2rad(self.margin_deg)
        if np.any(qd < self.model.lower) or np.any(qd > self.model.upper):
            raise RuntimeError("Command hard limit")
        if np.any(qd < self.model.lower + margin - 1e-10) or np.any(
            qd > self.model.upper - margin + 1e-10
        ):
            raise RuntimeError("Command soft limit")
        if np.any(q < self.model.lower) or np.any(q > self.model.upper):
            raise RuntimeError("Feedback hard limit")
        if (
            np.any(kp < 0)
            or np.any(kd < 0)
            or np.any(kp > c["kp_max"])
            or np.any(kd > c["kd_max"])
        ):
            raise RuntimeError("Gain limit")
        if np.any(abs(vd) > np.asarray(c["velocity"]) + 1e-9):
            raise RuntimeError("Velocity limit")
        if np.any(abs(ff) > self.torque_limit):
            raise RuntimeError("Feedforward torque limit")
        if dq is not None and np.any(abs(kp * (qd - q) + kd * (vd - vector(dq)) + ff) > self.torque_limit):
            raise RuntimeError("Estimated total torque limit")
        if max(abs(qd - q)) > self.tracking_limit_rad:
            raise RuntimeError("Tracking error")
        if (
            self.previous is not None
            and max(abs(qd - self.previous)) > c["max_command_step_rad"]
        ):
            raise RuntimeError("Command step")
        self.previous = qd.copy()


RIGHT_ARM = tuple(range(22, 29))
LEFT_ARM = tuple(range(15, 22))
HELD_JOINTS = (*LEFT_ARM, 29, 30)
HELD_TORQUE_LIMITS = (*(.5 * TAU_MAX), 15., 15.)
# Preserve the left-arm hold used with the 2026-12-04 standing feedback.
LEFT_HOLD_KP = (149.5, 138., 86.25, 103.5, 51.75, 40.25, 25.875)
LEFT_HOLD_KD = (16.88999333925, 14.63799422735, 7.88199689165, 9.0079964476,
                3.37799866785, 1.8015992895, 1.35119946715)
HELD_DEVIATION_RAD = .035
MAX_PREFLIGHT_DRIFT_RAD = .005
STANDING_FSM_IDS = {4, 703}


@dataclass(frozen=True)
class ArmFeedback:
    q: np.ndarray
    dq: np.ndarray
    tau_est: np.ndarray


def arm_feedback(state):
    motors = [state.motor_state[i] for i in RIGHT_ARM]
    return ArmFeedback(*(np.array([getattr(m, field) for m in motors], dtype=float)
                         for field in ("q", "dq", "tau_est")))


def held_joint_names(arm):
    return [name.replace("right_", "left_", 1) for name in arm.names] + ["head_pitch_joint", "head_yaw_joint"]


def held_joint_state(state, arm):
    motors = state.motor_state
    names = held_joint_names(arm)
    limits = {joint.get("name"): joint.find("limit") for joint in arm.tree.parent.values()}
    positions = {}
    valid = {}
    for index, name in zip(HELD_JOINTS, names):
        motor = motors[index]
        q = positions[name] = float(motor.q)
        limit = limits[name]
        valid[name] = (np.isfinite([q, motor.dq]).all()
                       and float(limit.get("lower")) <= q <= float(limit.get("upper")))
    return positions, valid


def check_estop(config):
    if config.get("estop_file") and Path(config["estop_file"]).exists():
        raise RuntimeError("External stop requested")


class LowStateReader:
    """Read-only rt/lowstate and GetFsmId connection, with no arm publisher."""

    def __init__(self, interface, model, config):
        self.interface = interface
        self.model = model
        self.config = config
        self.state = None
        self.last_tick = None
        self.state_time = 0.
        self.lock = threading.RLock()
        self.subscriber = None

    def connect(self):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        from unitree_sdk2py.h2.loco.h2_loco_client import LocoClient

        ChannelFactoryInitialize(0, self.interface)
        self.client = LocoClient()
        self.client.SetTimeout(1.0)
        self.client.Init()
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.subscriber.Init(self._state, 10)
        end = time.monotonic() + 5.
        while self.state is None:
            if time.monotonic() >= end:
                raise TimeoutError("No rt/lowstate within 5 s")
            time.sleep(.01)
        return self

    def _state(self, msg):
        with self.lock:
            if msg.tick != self.last_tick:
                self.last_tick = msg.tick
                self.state = msg
                self.state_time = time.monotonic()

    def snapshot(self):
        with self.lock:
            if self.state is None or time.monotonic() - self.state_time > self.config["feedback_timeout_s"]:
                raise TimeoutError("Stale lowstate")
            return self.state

    def fsm(self):
        return self.client.GetFsmId()

    def close(self):
        if self.subscriber is not None:
            self.subscriber.Close()
            self.subscriber = None


class RealBackend(LowStateReader):
    def __init__(self, interface, model, config, prepare=None, ramp_log=None, stop_count=lambda: 0, *,
                 running_gains=None):
        super().__init__(interface, model, config)
        self.prepare = prepare
        self.ramp_log = ramp_log
        self.stop_count = stop_count
        self.running_gains = running_gains
        self.guard = CommandGuard(model, config)
        self.quick_release_s = quick_release_duration(config)
        self.hold = None
        self.hold_tau = dict.fromkeys(HELD_JOINTS, 0.)
        self.hold_gains = dict(zip(LEFT_ARM, zip(LEFT_HOLD_KP, LEFT_HOLD_KD)))
        self.hold_gains.update({29: (40., 2.), 30: (40., 2.)})
        self.active = False
        self.enabled = False
        self.release_lock = threading.Lock()
        self.stop = threading.Event()
        self.last_write = 0.
        self.fault = None
        self.weight = 0.
        self.last_command = None
        self.publisher = None
        self.q_home = None

    def connect(self):
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        check_estop(self.config)
        super().connect()
        self.check_fsm()
        state = self.snapshot()
        current = self.feedback(state)
        self.q_home = current.q.copy()
        self.entry_margin_deg = min(self.config["soft_margin_deg"], self.model.limit_margin_deg(self.q_home))
        if self.entry_margin_deg <= 0:
            raise RuntimeError("Takeover pose is at or beyond a hard joint limit")
        self.guard.margin_deg = self.entry_margin_deg
        held, valid = held_joint_state(state, self.model)
        if not all(valid.values()):
            raise RuntimeError("Invalid left arm/head position")
        if self.prepare is not None:
            self.prepare(current.q, held)
        self.crc = CRC()
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.publisher = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.publisher.Init()
        self.check_fsm()
        check_estop(self.config)
        latest = self.snapshot()
        feedback = self.feedback(latest)
        held_now, valid_now = held_joint_state(latest, self.model)
        drift = np.r_[feedback.q - current.q, [held_now[n] - held[n] for n in held]]
        if not all(valid_now.values()) or np.max(abs(drift)) > MAX_PREFLIGHT_DRIFT_RAD:
            raise RuntimeError("Robot moved during preflight")
        if np.max(abs(feedback.dq)) > .05 or any(abs(latest.motor_state[i].dq) > .05 for i in HELD_JOINTS):
            raise RuntimeError("Upper body must be stationary before Arm SDK takeover")

        hold_tau = {}
        for i, limit in zip(HELD_JOINTS, HELD_TORQUE_LIMITS):
            try:
                tau = float(latest.motor_state[i].tau_est)
            except (AttributeError, TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError(f"Unsafe held torque: motor {i} invalid tau_est") from exc
            if not np.isfinite(tau) or abs(tau) > limit:
                raise RuntimeError(f"Unsafe held torque: motor {i} tau_est={tau:+.3f} N·m (limit ±{limit:g} N·m)")
            hold_tau[i] = tau

        self.hold = dict(zip(HELD_JOINTS, held_now.values()))
        self.hold_tau = hold_tau
        self.guard.previous = current.q.copy()
        scale = validate_gain_scale(self.config.get("startup_gain_scale", DEFAULT_REAL_GAIN_SCALE),
                                    "startup_gain_scale")
        initial = Command(current.q, np.zeros(7), np.asarray(self.config["kp"]) * scale,
                          np.asarray(self.config["kd"]) * scale, self.model.gravity(current.q))
        self.guard.check(initial, feedback.q, feedback.dq)
        end_gains = None
        if self.running_gains is not None:
            kp, kd = end_gains = tuple(map(vector, self.running_gains))
            self.guard.check(Command(initial.q, initial.dq, kp, kd, initial.tau), feedback.q, feedback.dq)
        check_estop(self.config)
        if self.stop_count():
            raise KeyboardInterrupt("Stopped before Arm SDK takeover")
        self.last_command = initial
        # Disable even if the enable call fails after transmission.
        self.enabled = True
        ret = self.client.EnableArmSDK()
        if ret != 0:
            raise RuntimeError(f"EnableArmSDK failed: {ret}")
        self.active = True
        self.last_write = time.monotonic()
        self.thread = threading.Thread(target=self._watchdog, daemon=True)
        self.thread.start()
        self._ramp(initial, 0., 1., end_gains=end_gains)
        return self

    def feedback(self, state=None):
        state = self.snapshot() if state is None else state
        feedback = arm_feedback(state)
        for values in (feedback.q, feedback.dq):
            vector(values)
        if np.any(feedback.q < self.model.lower) or np.any(feedback.q > self.model.upper):
            raise RuntimeError("Feedback hard limit")
        if not np.isfinite(feedback.tau_est).all() or np.any(abs(feedback.tau_est) > TAU_MAX * .9):
            raise RuntimeError("Measured torque limit")
        if self.hold is not None:
            for i, q in self.hold.items():
                delta = state.motor_state[i].q - q
                if not np.isfinite(delta) or abs(delta) > HELD_DEVIATION_RAD:
                    raise RuntimeError(f"Held left arm/head deviated: motor {i} delta={delta:+.3f} rad")
        return feedback

    def observe(self):
        feedback = self.feedback()
        return feedback.q, feedback.dq

    def check_fsm(self):
        ret, fsm = self.fsm()
        if ret != 0 or fsm not in STANDING_FSM_IDS:
            raise RuntimeError(f"Unsupported/unreadable H2 FSM: {ret}, {fsm}")

    def _publish(self, command, weight):
        with self.lock:
            for i, q in self.hold.items():
                m = self.cmd.motor_cmd[i]
                m.q = q
                m.dq = 0.
                m.tau = self.hold_tau[i]
                m.kp, m.kd = self.hold_gains[i]
            for j, i in enumerate(RIGHT_ARM):
                m = self.cmd.motor_cmd[i]
                m.q = float(command.q[j])
                m.dq = float(command.dq[j])
                m.kp = float(command.kp[j])
                m.kd = float(command.kd[j])
                m.tau = float(command.tau[j])
            self.cmd.motor_cmd[31].q = float(weight)
            self.cmd.crc = self.crc.Crc(self.cmd)
            if self.publisher.Write(self.cmd) is False:
                raise RuntimeError("rt/arm_sdk write failed")
            self.last_write = time.monotonic()
            self.weight = weight
            self.last_command = command

    def send(self, command, feedback=None):
        with self.lock:
            if self.fault:
                raise RuntimeError(self.fault)
            if not self.active:
                raise RuntimeError("Arm SDK not active")
            check_estop(self.config)
            q, dq = self.observe() if feedback is None else (feedback.q, feedback.dq)
            self.guard.check(command, q, dq)
            self._publish(command, 1.)

    def _ramp(self, command, start, end, *, quick=False, end_gains=None):
        period = 1 / self.config["control_hz"]
        count = max(1, round((self.quick_release_s if quick else self.config["weight_ramp_s"]) / period))
        budget = torque_budget(self.config["torque_fraction"]) if quick else None
        began = time.monotonic()
        taking_over = end > start
        for i in range(count + 1):
            if not taking_over and not quick and (self.stop_count() >= 2 or
                    (self.config.get("estop_file") and Path(self.config["estop_file"]).exists())):
                self._quick_release()
                return
            with self.lock:
                if taking_over:
                    if self.fault or not self.active:
                        raise RuntimeError(self.fault or "Aborted weight ramp")
                    check_estop(self.config)
                    if self.stop_count() >= 2:
                        raise RuntimeError("Immediate release requested")
                try:
                    feedback = self.feedback()
                except (TimeoutError, RuntimeError, ValueError):
                    if taking_over:
                        raise
                    return
                t = i / count
                s = t**3 * (10 + t * (-15 + 6 * t))
                applied = command
                if quick:
                    if self.model.limit_margin_deg(feedback.q) <= 0:
                        return
                    gravity = np.clip(self.model.gravity(feedback.q), -budget, budget)
                    pd = command.kp * (command.q - feedback.q) - command.kd * feedback.dq
                    remaining = budget - abs(gravity)
                    scale = np.minimum(1., remaining / np.maximum(abs(pd), 1e-12))
                    applied = Command(command.q, command.dq, command.kp * scale, command.kd * scale, gravity)
                elif end_gains is not None:
                    kp, kd = end_gains
                    applied = Command(command.q, command.dq, (1 - s) * command.kp + s * kp,
                                      (1 - s) * command.kd + s * kd, command.tau)
                if taking_over:
                    self.guard.check(applied, feedback.q, feedback.dq)
                self._publish(applied, start + (end - start) * s)
            if self.ramp_log is not None:
                self.ramp_log(self.last_write, "ramp_in" if taking_over else "ramp_out", feedback, applied)
            if i < count:
                time.sleep(max(0., began + (i + 1) * period - time.monotonic()))

    def _quick_release(self):
        if self.fault and self.fault.startswith(("Unsupported/unreadable H2 FSM", "Feedback hard limit")):
            return
        try:
            feedback = self.feedback()
            if self.model.limit_margin_deg(feedback.q) <= 0:
                return
        except (RuntimeError, TimeoutError, ValueError):
            return  # Unreliable feedback: let firmware take over immediately.
        last = self.last_command
        hold = Command(feedback.q, np.zeros(7), last.kp, last.kd, np.zeros(7))
        self._ramp(hold, self.weight, 0., quick=True)

    def _watchdog(self):
        last_fsm = time.monotonic()
        while not self.stop.wait(.02):
            try:
                self.feedback()
                check_estop(self.config)
                if time.monotonic() - self.last_write > self.config["feedback_timeout_s"]:
                    raise TimeoutError("Command deadline missed")
                if time.monotonic() - last_fsm > .5:
                    self.check_fsm()
                    last_fsm = time.monotonic()
            except Exception as exc:
                with self.lock:
                    self.fault = str(exc)
                try:
                    self.close()
                except (OSError, RuntimeError) as release_error:
                    self.fault = f"{exc} / {release_error}"
                return

    def close(self):
        with self.release_lock:
            with self.lock:
                self.active = False
                self.stop.set()
            try:
                if self.enabled:
                    try:
                        if self.weight > 0 and self.last_command is not None:
                            last = self.last_command
                            if self.fault or self.stop_count() >= 2:
                                self._quick_release()
                            else:
                                hold = Command(last.q, np.zeros(7), last.kp, last.kd, last.tau)
                                self._ramp(hold, self.weight, 0.)
                    finally:
                        try:
                            ret = self.client.DisableArmSDK()
                            if ret != 0:
                                raise RuntimeError(f"DisableArmSDK failed: {ret}")
                        finally:
                            self.enabled = False
            finally:
                if self.publisher is not None:
                    self.publisher.Close()
                    self.publisher = None
                super().close()

    def __exit__(self, exc_type, exc, traceback):
        if exc is not None and not isinstance(exc, KeyboardInterrupt):
            self.fault = self.fault or str(exc)
        self.close()

    def __enter__(self):
        try:
            return self.connect()
        except BaseException as exc:
            if not isinstance(exc, KeyboardInterrupt):
                self.fault = self.fault or str(exc)
            self.close()
            raise
