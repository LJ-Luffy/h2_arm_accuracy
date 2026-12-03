"""Motor-field controller; no truth-state, payload identification or mocap feedback.

A bounded, leaky error integrator learns residual holding torque. Smooth velocity
gating prevents adaptation to acceleration loads. Deadband freezes learning;
conditional integration prevents saturation wind-up.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import yaml
from .model import ArmKinematics, ROOT, TAU_MAX, vector

MODES = ("pd_baseline", "pd_tuned", "pd_gravity", "adaptive_precision")
DEFAULT_REAL_GAIN_SCALE = .5


def load_config(path=None):
    return yaml.safe_load(Path(path or ROOT / "config/arm_controller.yaml").read_text())


@dataclass
class Command:
    q: np.ndarray
    dq: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau: np.ndarray

    def as_tuple(self):
        return self.q, self.dq, self.kp, self.kd, self.tau


class PrecisionController:
    def __init__(
        self, mode="adaptive_precision", config=None, model=None, gain_scale=1.0
    ):
        if mode not in MODES:
            raise ValueError("Unknown controller mode")
        if not np.isfinite(gain_scale) or not 0 < gain_scale <= 1:
            raise ValueError("gain_scale in (0,1]")
        self.config = load_config() if config is None else dict(config)
        c = self.config
        self.model = model or ArmKinematics(tcp_link=c["tcp_link"])
        self.mode = mode
        for key in (
            "integral_deadband_rad",
            "integral_leak_per_s",
            "integral_motion_leak_per_s",
        ):
            if not np.isfinite(c[key]) or c[key] < 0:
                raise ValueError(f"Invalid {key}")
        if not np.isfinite(c["adapt_velocity_rad_s"]) or c["adapt_velocity_rad_s"] <= 0:
            raise ValueError("adapt_velocity_rad_s must be positive")
        if not np.isfinite(c["control_hz"]) or not 20 <= c["control_hz"] <= 500:
            raise ValueError("control_hz outside supported range")
        for key in (
            "kp",
            "kd",
            "ki",
            "integral_limit",
            "feedforward_slew_nm_s",
            "kp_max",
            "kd_max",
        ):
            c[key] = vector(c[key]).copy()
            if np.any(c[key] < 0):
                raise ValueError(f"Negative {key}")
        if np.any(c["kp"] > c["kp_max"]) or np.any(c["kd"] > c["kd_max"]):
            raise ValueError("Unsafe gains")
        if not 0 < c["torque_fraction"] <= 0.8:
            raise ValueError("Unsafe torque budget")
        self.kp = (np.full(7, 80.0) if mode == "pd_baseline" else c["kp"]) * gain_scale
        self.kd = (np.full(7, 1.5) if mode == "pd_baseline" else c["kd"]) * gain_scale
        self.ki = c["ki"] * gain_scale
        self.budget = TAU_MAX * c["torque_fraction"]
        self.disturbance = np.zeros(7)
        self.last_ff = None
        self.saturated = np.zeros(7, dtype=bool)

    def reset(self):
        self.disturbance[:] = 0
        self.last_ff = None

    def update(self, q, dq, q_des, dq_des, dt):
        q, dq, q_des, dq_des = map(vector, (q, dq, q_des, dq_des))
        if not np.isfinite(dt) or not 0 < dt <= 0.05:
            raise ValueError("dt must be in (0,.05]")
        c = self.config
        e = q_des - q
        vel = np.zeros(7) if self.mode == "pd_baseline" else dq_des.copy()
        pd = self.kp * e + self.kd * (vel - dq)
        g = (
            self.model.gravity(q)
            if self.mode in ("pd_gravity", "adaptive_precision")
            else np.zeros(7)
        )
        if self.mode == "adaptive_precision":
            gate = float(
                np.exp(-((np.max(abs(dq_des)) / c["adapt_velocity_rad_s"]) ** 2))
            )
            active = abs(e) > c["integral_deadband_rad"]
            increment = gate * self.ki * e * active * dt
            leak = (
                c["integral_leak_per_s"] * gate
                + c["integral_motion_leak_per_s"] * (1 - gate)
            ) * dt
            candidate = (1 - leak) * self.disturbance + increment
            total = pd + g + candidate
            reject = (abs(total) > self.budget) & (increment * total > 0)
            candidate = np.where(reject, self.disturbance, candidate)
            self.disturbance = np.clip(
                candidate, -c["integral_limit"], c["integral_limit"]
            )
        ff = g + self.disturbance
        if self.last_ff is not None:
            step = c["feedforward_slew_nm_s"] * dt
            ff = np.clip(ff, self.last_ff - step, self.last_ff + step)
        # Limit FF itself and the estimated complete five-field torque. If PD
        # alone exhausts the budget, shorten q_des (never hide it in tau_ff).
        ff = np.clip(ff, -self.budget, self.budget)
        remaining = self.budget - abs(ff)
        bounded_pd = np.clip(pd, -remaining, remaining)
        safe_q = q_des + (bounded_pd - pd) / np.maximum(self.kp, 1e-12)
        self.saturated = abs(pd - bounded_pd) > 1e-10
        self.last_ff = ff.copy()
        return Command(safe_q, vel, self.kp.copy(), self.kd.copy(), ff)
