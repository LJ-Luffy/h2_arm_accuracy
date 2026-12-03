"""Rest-to-rest quintics. Exact maxima: |s'|=15/8, |s''|=10/sqrt(3)."""

from dataclasses import dataclass
import numpy as np
from .model import vector


@dataclass
class MinimumJerk:
    start: np.ndarray
    end: np.ndarray
    duration: float

    @classmethod
    def plan(cls, start, end, velocity, acceleration, min_duration=0.3):
        start, end = vector(start).copy(), vector(end).copy()
        v, a = vector(velocity), vector(acceleration)
        if (
            np.any(v <= 0)
            or np.any(a <= 0)
            or not np.isfinite(min_duration)
            or min_duration <= 0
        ):
            raise ValueError("Trajectory limits must be positive")
        delta = abs(end - start)
        T = max(
            min_duration,
            float(np.max(1.875 * delta / v)),
            float(np.sqrt(np.max((10 / np.sqrt(3)) * delta / a))),
        )
        return cls(start, end, T)

    def sample(self, t):
        if not np.isfinite(t):
            raise ValueError("Nonfinite time")
        if t <= 0:
            return self.start.copy(), np.zeros(7), np.zeros(7)
        if t >= self.duration:
            return self.end.copy(), np.zeros(7), np.zeros(7)
        u = t / self.duration
        d = self.end - self.start
        s = u**3 * (10 + u * (-15 + 6 * u))
        ds = 30 * u * u * (1 - u) ** 2 / self.duration
        dds = 60 * u * (1 - 3 * u + 2 * u * u) / self.duration**2
        return self.start + d * s, d * ds, d * dds


class Trajectory:
    def __init__(self, segments):
        self.segments = segments
        self.duration = sum(s.duration for s in segments)

    def sample(self, t):
        for s in self.segments:
            if t <= s.duration:
                return s.sample(t)
            t -= s.duration
        return self.segments[-1].sample(self.segments[-1].duration)


def plan_approach(start, target, config, model=None, consistent=True):
    target = vector(target)
    v = vector(config["velocity"])
    a = vector(config["acceleration"])
    segments = []
    if consistent:
        # Joint-space direction is invariant across visits, including wrist gears.
        pre = target - vector(config["approach_offset_rad"])
        margin = np.deg2rad(config.get("soft_margin_deg", 15.0))
        if model is not None and (
            np.any(pre < model.lower + margin)
            or np.any(pre > model.upper - margin)
        ):
            raise ValueError("Approach prepoint violates soft limits")
        segments.append(MinimumJerk.plan(start, pre, v, a))
        segments.append(
            MinimumJerk.plan(
                pre,
                target,
                v * config["approach_speed_scale"],
                a * 0.4,
                config["approach_min_s"],
            )
        )
    else:
        segments.append(MinimumJerk.plan(start, target, v, a))
    return Trajectory(segments)
