"""Single-segment seven-axis rest-to-rest motion."""

from dataclasses import dataclass
import numpy as np
from .model import vector


@dataclass
class MinimumJerk:
    start: np.ndarray
    end: np.ndarray
    duration: float

    @property
    def speed_bound(self):
        return 1.875 * abs(self.end - self.start) / self.duration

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


def plan_approach(start, target, config):
    return MinimumJerk.plan(start, target, config["velocity"], config["acceleration"])
