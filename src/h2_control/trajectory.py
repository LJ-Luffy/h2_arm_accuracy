"""Seven-axis rest-to-rest motion and a C² splice with a fixed approach tangent."""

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


@dataclass
class ApproachTail:
    start: np.ndarray
    end: np.ndarray
    duration: float

    @property
    def speed_bound(self):
        return 2 * abs(self.end - self.start) / self.duration

    def sample(self, t):
        u = np.clip(t / self.duration, 0, 1)
        w = 1 - u
        d = self.end - self.start
        s = u * (2 + u * u * (u - 2))
        return (
            self.start + d * s,
            d * (2 * w**2 * (1 + 2 * u) / self.duration),
            d * (-12 * u * w / self.duration**2),
        )


@dataclass
class ApproachBlend:
    chord: MinimumJerk
    join_velocity: np.ndarray
    detour: np.ndarray
    power: int

    @property
    def start(self):
        return self.chord.start

    @property
    def end(self):
        return self.chord.end

    @property
    def duration(self):
        return self.chord.duration

    @property
    def speed_bound(self):
        return self.chord.speed_bound + abs(self.join_velocity) + 4.01 * abs(self.detour) / self.duration

    def sample(self, t):
        q, v, a = self.chord.sample(t)
        u = np.clip(t / self.duration, 0, 1)
        w = 1 - u
        # Quintic boundary basis: B(0)=B'(0)=B''(0)=B(1)=B''(1)=0, B'(1)=1.
        b = u**3 * w * (3 * u - 4)
        db = u**2 * (-12 + u * (28 - 15 * u))
        ddb = -12 * u * w * (2 - 5 * u)
        k = self.power
        peak = (k / (k + 3))**k * (3 / (k + 3))**3
        h = u**k * w**3 / peak
        dh = u**(k - 1) * w**2 * (k * w - 3 * u) / peak
        ddh = (k * (k - 1) * u**(k - 2) * w**3 - 6 * k * u**(k - 1) * w**2 + 6 * u**k * w) / peak
        return (
            q + self.join_velocity * self.duration * b + self.detour * h,
            v + self.join_velocity * db + self.detour * dh / self.duration,
            a + self.join_velocity * ddb / self.duration + self.detour * ddh / self.duration**2,
        )


class Trajectory:
    def __init__(self, segments):
        self.segments = segments
        self.duration = sum(s.duration for s in segments)

    def sample(self, t):
        if not np.isfinite(t):
            raise ValueError("Nonfinite time")
        if t >= self.duration:
            return self.segments[-1].end.copy(), np.zeros(7), np.zeros(7)
        for s in self.segments[:-1]:
            if t <= s.duration:
                return s.sample(t)
            t -= s.duration
        return self.segments[-1].sample(t)


def plan_approach(start, target, config, model=None, consistent=True):
    start, target = vector(start).copy(), vector(target).copy()
    v = vector(config["velocity"])
    a = vector(config["acceleration"])
    offset = vector(config["approach_offset_rad"]) if consistent else np.zeros(7)
    if not offset.any():
        return Trajectory([MinimumJerk.plan(start, target, v, a)])

    pre = target - offset
    margin = np.deg2rad(config.get("soft_margin_deg", 15.0))
    if model is not None and (np.any(pre < model.lower + margin) or np.any(pre > model.upper - margin)):
        raise ValueError("Approach prepoint violates soft limits")
    scale, minimum = config["approach_speed_scale"], config["approach_min_s"]
    if (np.any(v <= 0) or np.any(a <= 0) or not 0 < scale < 1
            or not np.isfinite(minimum) or minimum <= 0):
        raise ValueError("Trajectory limits must be positive and approach speed scale in (0, 1)")
    tail_time = max(
        minimum, np.max(2 * abs(offset) / (v * scale)),
        np.sqrt(np.max(3 * abs(offset) / (a * .4))),
    )
    join_velocity = 2 * offset / tail_time
    delta = pre - start
    length = np.linalg.norm(offset)
    forward = offset / length
    longitudinal = delta @ forward
    transverse = delta - longitudinal * forward
    detour = np.zeros(7)
    if np.linalg.norm(transverse) < .05 * length:
        # Returning to the same target would reverse on a line. A small
        # orthogonal excursion makes the reversal a turn with nonzero speed.
        basis = np.eye(7)[np.argmin(abs(forward))]
        normal = basis - (basis @ forward) * forward
        if np.linalg.norm(transverse) > 1e-12:
            side = transverse / np.linalg.norm(transverse)
            # Pick a basis direction independently of both motion vectors.
            normals = np.eye(7) - np.outer(forward, forward) - np.outer(side, side)
            normal = normals[np.argmax(np.linalg.norm(normals, axis=1))]
        detour = .60 * length * normal / np.linalg.norm(normal)

    # Bounds from the derivatives of S (the minimum-jerk chord), B and h.
    main_v = 1.875 * abs(delta) + 4.01 * abs(detour)
    main_a = (10 / np.sqrt(3)) * abs(delta) + 29 * abs(detour)
    blend_a = 4 * abs(join_velocity)
    main_time = max(.3, np.max(main_v / (v - abs(join_velocity))),
                    np.max((blend_a + np.sqrt(blend_a**2 + 4 * a * main_a)) / (2 * a)))
    # The two bump shapes peak at different times. If the longitudinal
    # velocity vanishes at the first peak, use the second to avoid cancellation.
    mid_velocity = 1.875 * longitudinal / main_time - .4375 * (join_velocity @ forward)
    power = 4 if abs(mid_velocity) < 1e-9 else 3
    return Trajectory([
        ApproachBlend(MinimumJerk(start, pre, main_time), join_velocity, detour, power),
        ApproachTail(pre, target, tail_time),
    ])
