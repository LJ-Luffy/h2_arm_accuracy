"""H2 DDS transport. Imports the optional Unitree SDK only when connecting.

Software limits are supplementary: the five-field interface does not expose a
firmware torque clamp. Require the robot's physical emergency stop and firmware
protections. Never use mocap truth to drive the controller.
"""

from pathlib import Path
import threading
import time
import numpy as np
from .model import TAU_MAX, vector
from .controller import Command


class CommandGuard:
    def __init__(self, model, config):
        self.model = model
        self.c = config
        self.previous = None

    def check(self, command, q):
        q = vector(q)
        a = [vector(v) for v in command.as_tuple()]
        qd, vd, kp, kd, ff = a
        c = self.c
        margin = np.deg2rad(c["soft_margin_deg"])
        if np.any(qd < self.model.lower + margin) or np.any(
            qd > self.model.upper - margin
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
        if np.any(abs(ff) > TAU_MAX * c["torque_fraction"] + 1e-9):
            raise RuntimeError("Feedforward torque limit")
        if max(abs(qd - q)) > c["max_tracking_error_rad"]:
            raise RuntimeError("Tracking error")
        if (
            self.previous is not None
            and max(abs(qd - self.previous)) > c["max_command_step_rad"]
        ):
            raise RuntimeError("Command step")
        self.previous = qd.copy()


class RealBackend:
    def __init__(self, interface, model, config, prepare=None):
        self.prepare = prepare
        self.interface = interface
        self.model = model
        self.config = config
        self.guard = CommandGuard(model, config)
        self.state = None
        self.last_tick = None
        self.state_time = 0.0
        self.hold = None
        self.active = False
        self.enabled = False
        self.lock = threading.RLock()
        self.release_lock = threading.Lock()
        self.stop = threading.Event()
        self.last_write = 0.0
        self.fault = None
        self.weight = 0.0
        self.last_command = None

    def connect(self):
        from unitree_sdk2py.core.channel import (
            ChannelFactoryInitialize,
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.h2.loco.h2_loco_client import LocoClient
        from unitree_sdk2py.utils.crc import CRC

        ChannelFactoryInitialize(0, self.interface)
        self.crc = CRC()
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.client = LocoClient()
        self.client.SetTimeout(1.0)
        self.client.Init()
        self.check_fsm()
        self.publisher = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.publisher.Init()
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.subscriber.Init(self._state, 10)
        end = time.monotonic() + 5
        while self.state is None:
            if time.monotonic() > end:
                raise TimeoutError("No rt/lowstate within 5 s")
            time.sleep(0.01)
        q, _ = self.observe()
        if self.prepare is not None:
            self.prepare(q)  # expensive geometry check before EnableArmSDK
            latest, _ = self.observe()
            if max(abs(latest - q)) > self.config["max_command_step_rad"]:
                raise RuntimeError("Robot moved during preflight")
            q = latest
        with self.lock:
            self.hold = {
                i: float(self.state.motor_state[i].q) for i in [*range(15, 22), 29, 30]
            }
        if not np.isfinite(list(self.hold.values())).all():
            raise RuntimeError("Invalid held joint state")
        self.guard.previous = q.copy()
        scale = float(self.config.get("startup_gain_scale", 0.5))
        if not 0 < scale <= 1:
            raise ValueError("Unsafe startup gain scale")
        initial = Command(
            q,
            np.zeros(7),
            np.asarray(self.config["kp"]) * scale,
            np.asarray(self.config["kd"]) * scale,
            self.model.gravity(q),
        )
        self.guard.check(initial, q)
        self.last_command = initial
        # Mark attempted enable so finally always disables even on a transport error.
        self.enabled = True
        ret = self.client.EnableArmSDK()
        if ret != 0:
            raise RuntimeError(f"EnableArmSDK failed: {ret}")
        self.active = True
        self.last_write = time.monotonic()
        self.thread = threading.Thread(target=self._watchdog, daemon=True)
        self.thread.start()
        self._ramp(initial, 0.0, 1.0)
        return self

    def _state(self, msg):
        # Callback never mutates the snapshot after publication.
        with self.lock:
            if msg.tick == self.last_tick:
                return
            self.last_tick = msg.tick
            self.state = msg
            self.state_time = time.monotonic()

    def observe(self):
        with self.lock:
            if (
                self.state is None
                or time.monotonic() - self.state_time
                > self.config["feedback_timeout_s"]
            ):
                raise TimeoutError("Stale lowstate")
            q = np.array([self.state.motor_state[i].q for i in range(22, 29)])
            dq = np.array([self.state.motor_state[i].dq for i in range(22, 29)])
            torque = np.array(
                [self.state.motor_state[i].tau_est for i in range(22, 29)]
            )
            if not np.isfinite(torque).all() or np.any(abs(torque) > TAU_MAX * 0.9):
                raise RuntimeError("Measured torque limit")
            if self.hold is not None and any(
                not np.isfinite(self.state.motor_state[i].q)
                or abs(self.state.motor_state[i].q - q) > 0.2
                for i, q in self.hold.items()
            ):
                raise RuntimeError("Held left arm/head deviated")
        return vector(q), vector(dq)

    def check_fsm(self):
        ret, fsm = self.client.GetFsmId()
        if ret != 0 or fsm not in {4, 703}:
            raise RuntimeError(f"Unsupported/unreadable H2 FSM: {ret}, {fsm}")

    def _publish(self, command, weight):
        with self.lock:
            for i, q in self.hold.items():
                m = self.cmd.motor_cmd[i]
                m.q = q
                m.dq = 0.0
                m.tau = 0.0
                m.kp = 30.0 if i >= 29 else 60.0
                m.kd = 1.0 if i >= 29 else 3.0
            for j, i in enumerate(range(22, 29)):
                m = self.cmd.motor_cmd[i]
                m.q = float(command.q[j])
                m.dq = float(command.dq[j])
                m.kp = float(command.kp[j])
                m.kd = float(command.kd[j])
                m.tau = float(command.tau[j])
            self.cmd.motor_cmd[31].q = float(weight)
            self.cmd.crc = self.crc.Crc(self.cmd)
            self.publisher.Write(self.cmd)
            self.last_write = time.monotonic()
            self.weight = weight
            self.last_command = command

    def send(self, command):
        with self.lock:
            if self.fault:
                raise RuntimeError(self.fault)
            if not self.active:
                raise RuntimeError("Arm SDK not active")
            q, _ = self.observe()
            self.guard.check(command, q)
            self._publish(command, 1.0)

    def _ramp(self, command, start, end):
        count = max(2, round(self.config["weight_ramp_s"] * self.config["control_hz"]))
        for t in np.linspace(0, 1, count):
            if end > start:
                if self.fault or not self.active:
                    raise RuntimeError("Aborted weight ramp")
                self.observe()
            s = t**3 * (10 + t * (-15 + 6 * t))
            self._publish(command, start + (end - start) * s)
            time.sleep(1 / self.config["control_hz"])

    def _watchdog(self):
        last_fsm = time.monotonic()
        while not self.stop.wait(0.02):
            try:
                self.observe()
                if (
                    self.config.get("estop_file")
                    and Path(self.config["estop_file"]).exists()
                ):
                    raise RuntimeError("External stop requested")
                if (
                    time.monotonic() - self.last_write
                    > self.config["feedback_timeout_s"]
                ):
                    raise TimeoutError("Command deadline missed")
                if time.monotonic() - last_fsm > 0.5:
                    self.check_fsm()
                    last_fsm = time.monotonic()
            except Exception as exc:
                self.fault = str(exc)
                self.close()
                return

    def close(self):
        with self.release_lock:
            with self.lock:
                self.active = False
                self.stop.set()
            if self.enabled:
                try:
                    if self.last_command is not None:
                        last = self.last_command
                        hold = Command(last.q, np.zeros(7), last.kp, last.kd, last.tau)
                        self._ramp(hold, self.weight, 0.0)
                finally:
                    # Even a failed fade or publisher exception must reach Disable.
                    try:
                        ret = self.client.DisableArmSDK()
                        if ret != 0:
                            raise RuntimeError(f"DisableArmSDK failed: {ret}")
                    finally:
                        self.enabled = False

    def __enter__(self):
        try:
            return self.connect()
        except BaseException:
            self.close()
            raise

    def __exit__(self, *args):
        self.close()
