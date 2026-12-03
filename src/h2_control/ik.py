"""Bounded multi-start damped least squares with a projected secondary objective."""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .model import ArmKinematics, vector
from .geometry import SafetyGeometry
from h2_accuracy.calibration import validate_transform


@dataclass
class IKResult:
    q: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    manipulability: float
    sigma_min: float
    limit_margin_deg: float
    clearance_mm: float
    iterations: int


def solve_ik(
    target,
    seed=None,
    *,
    model=None,
    starts=8,
    margin_deg=15.0,
    clearance_m=0.015,
    max_iterations=180,
    random_seed=7,
    secondary=True,
):
    model = model or ArmKinematics()
    target = validate_transform(target, "IK target")
    if not 0 <= margin_deg < 30 or starts < 1 or max_iterations < 1 or clearance_m < 0:
        raise ValueError("Invalid IK bounds")
    geo = SafetyGeometry(model)
    lo = model.lower + np.deg2rad(margin_deg)
    hi = model.upper - np.deg2rad(margin_deg)
    rng = np.random.default_rng(random_seed)
    seeds = [np.clip(vector(seed) if seed is not None else (lo + hi) / 2, lo, hi)]
    seeds += [rng.uniform(lo, hi) for _ in range(starts - 1)]

    def error(q):
        T = model.fk(q)
        return np.r_[
            target[:3, 3] - T[:3, 3],
            Rotation.from_matrix(target[:3, :3] @ T[:3, :3].T).as_rotvec(),
        ]

    def objective(q):
        qual = model.quality(q)
        normalized = (q - (hi + lo) / 2) / (hi - lo)
        return (
            0.15 * np.dot(normalized, normalized)
            - 0.015 * np.log(qual["manipulability"] + 1e-9)
            + 8 * max(0, 0.06 - geo.clearance(q)) ** 2
        )

    for initial in seeds:
        q = initial.copy()
        for iteration in range(max_iterations):
            e = error(q)
            p_err = np.linalg.norm(e[:3])
            r_err = np.linalg.norm(e[3:])
            if p_err < 2e-8 and r_err < 2e-8:
                if geo.clearance(q) >= clearance_m:
                    return IKResult(
                        q,
                        p_err,
                        r_err,
                        **model.quality(q),
                        clearance_mm=geo.clearance(q) * 1000,
                        iterations=iteration,
                    )
            J = model.jacobian(q)
            damping = 1e-5 + min(0.03, np.linalg.norm(e) * 0.015)
            pinv = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), np.eye(6))
            dq = pinv @ e
            if secondary and iteration % 4 == 0:
                grad = np.zeros(7)
                h = 1e-4
                for j in range(7):
                    d = np.eye(7)[j] * h
                    grad[j] = (objective(q + d) - objective(q - d)) / (2 * h)
                dq -= (
                    min(0.08, np.linalg.norm(e) + 0.001) * (np.eye(7) - pinv @ J) @ grad
                )
            dq *= min(1.0, 0.22 / max(np.linalg.norm(dq), 1e-12))
            accepted = False
            for scale in (1.0, 0.5, 0.25, 0.1, 0.025):
                trial = np.clip(q + scale * dq, lo, hi)
                if np.linalg.norm(error(trial)) < np.linalg.norm(e) + 1e-12:
                    q = trial
                    accepted = True
                    break
            if not accepted:
                break
    raise ValueError(
        "No safe IK solution within tolerance; change target or increase starts"
    )
