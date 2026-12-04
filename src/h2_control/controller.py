"""Motor-field controller; no truth-state, payload identification or mocap feedback.

A bounded, leaky error integrator learns residual holding torque. Smooth velocity
gating prevents adaptation to acceleration loads. Deadband freezes learning;
conditional integration prevents saturation wind-up.
"""

from dataclasses import dataclass
from numbers import Real
from pathlib import Path
import numpy as np
import yaml
from .model import ArmKinematics, ROOT, TAU_MAX, vector

MODES = ("pd_baseline", "pd_tuned", "pd_gravity", "adaptive_precision")
DEFAULT_REAL_GAIN_SCALE = .5


def load_config(path=None):
    config = yaml.safe_load(Path(path or ROOT / "config/arm_controller.yaml").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("控制配置须为 YAML 对象")
    return config


def validate_gain_scale(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1:
        raise ValueError(f"{name} must be a number in (0, 1]")
    return float(value)


def gain_scales(gain_scale, position_scale, damping_scale, integral_scale):
    base = validate_gain_scale(gain_scale, "gain_scale")
    position = base if position_scale is None else validate_gain_scale(position_scale, "position_scale")
    damping = base if damping_scale is None else validate_gain_scale(damping_scale, "damping_scale")
    integral = np.asarray(integral_scale, dtype=object)
    if integral.shape not in ((), (7,)) or any(
        isinstance(value, bool) or not isinstance(value, Real) for value in integral.flat
    ):
        raise ValueError("integral_scale must be a number or a list of seven numbers")
    integral = np.broadcast_to(integral.astype(float), (7,)).copy()
    if not np.isfinite(integral).all() or np.any(integral < 0) or np.any(integral * base > 1):
        raise ValueError("integral_scale * gain_scale must be in [0, 1] on each axis")
    return base, position, damping, integral


def real_gain_scales(config, gain_scale):
    for name in ("real_position_scale", "real_damping_scale"):
        if name in config:
            validate_gain_scale(config[name], name)
    return gain_scales(gain_scale, config.get("real_position_scale"), config.get("real_damping_scale"),
                       config.get("real_integral_gain_scale", 1.))


def torque_budget(fraction):
    if isinstance(fraction, bool) or not isinstance(fraction, Real) or not 0 < fraction <= .8:
        raise ValueError("Unsafe torque budget")
    return TAU_MAX * fraction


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
        self, mode="adaptive_precision", config=None, model=None, gain_scale=1.0,
        *, position_scale=None, damping_scale=None, integral_scale=1.0,
    ):
        if mode not in MODES:
            raise ValueError("Unknown controller mode")
        gain_scale, position_scale, damping_scale, integral_scale = gain_scales(
            gain_scale, position_scale, damping_scale, integral_scale)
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
        self.kp = np.minimum(80. * position_scale, c["kp_max"]) if mode == "pd_baseline" else c["kp"] * position_scale
        self.kd = np.minimum(1.5 * damping_scale, c["kd_max"]) if mode == "pd_baseline" else c["kd"] * damping_scale
        self.ki = c["ki"] * gain_scale * integral_scale
        self.budget = torque_budget(c["torque_fraction"])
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
        # Limit the complete five-field torque by backing off the active PD term.
        ff = np.clip(ff, -self.budget, self.budget)
        remaining = self.budget - abs(ff)
        bounded_pd = np.clip(pd, -remaining, remaining)
        correction = bounded_pd - pd
        safe_q = q_des + np.divide(correction, self.kp, out=np.zeros(7), where=self.kp > 0)
        vel += np.divide(correction, self.kd, out=np.zeros(7), where=(self.kp == 0) & (self.kd > 0))
        self.saturated = abs(pd - bounded_pd) > 1e-10
        self.last_ff = ff.copy()
        return Command(safe_q, vel, self.kp.copy(), self.kd.copy(), ff)
