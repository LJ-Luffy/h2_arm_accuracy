"""Two fixed feet at H2 URDF zero; whole-body mass includes the mounted hand."""

import json

import numpy as np
from scipy.spatial import ConvexHull

from .model import ROOT

MESH_BOUNDS = ROOT / "models/assembled/mesh_bounds.json"
WORKCELL_MIN_M = np.array([.035, -.46, -.28])
WORKCELL_MAX_M = np.array([.46, -.06, .28])
MAX_COM_SHIFT_M = .020
MIN_SUPPORT_MARGIN_M = .060
REAL_MAX_COM_SHIFT_M = .030
REAL_MIN_SUPPORT_FLOOR_M = .040
REAL_SUPPORT_ENTRY_SLACK_M = .005
BENCH_HEIGHT_M = .85
BENCH_XY_M = np.array([[.30, -.56], [.82, .22]])
BENCH_THICKNESS_M = .025


def support_polygon(tree, bounds):
    poses = tree.poses("pelvis")[0]
    torso = np.linalg.inv(poses["torso_link"])
    feet = []
    for side in ("left", "right"):
        name = f"{side}_ankle_pitch_link"
        sole = np.asarray(bounds[name]["sole_contact_polygon_m"])
        T = torso @ poses[name]
        feet.append(sole @ T[:3, :3].T + T[:3, 3])
    support = np.vstack(feet)
    if np.ptp(support[:, 2]) > 1e-6:
        raise ValueError("H2 zero-stance sole contacts are not coplanar")
    hull = ConvexHull(support[:, :2])
    return feet, support[hull.vertices, :2], hull.equations, float(-support[:, 2].mean())


def bench_box(torso_height):
    center = np.r_[BENCH_XY_M.mean(axis=0),
                   BENCH_HEIGHT_M - torso_height - BENCH_THICKNESS_M / 2]
    half = np.r_[np.ptp(BENCH_XY_M, axis=0) / 2, BENCH_THICKNESS_M / 2]
    return center, np.eye(3), half


class StandingGeometry:
    def __init__(self, arm, hand_mass_scale=1.0, *, held_positions=None, reference_q=None):
        if not np.isfinite(hand_mass_scale) or hand_mass_scale <= 0:
            raise ValueError("Hand mass scale must be positive")
        self.arm = arm
        self.feet, self.support_xy, self.edges, self.torso_height_m = support_polygon(
            arm.tree, json.loads(MESH_BOUNDS.read_text())
        )
        poses = arm.tree.poses("pelvis")[0]
        zero = np.zeros(7)
        mass, center, _ = arm.tree.aggregate("pelvis")
        # The URDF wrist group aggregates the hand with the wrist, clamp and
        # markers. Keep the original first moment when deriving the static mass.
        self.moving_mass = arm.mass.copy()
        self.moving_com = arm.com.copy()
        torso = poses["torso_link"]
        center_torso = torso[:3, :3].T @ (center - torso[:3, 3])
        self.static_moment = center_torso * mass - self.moment(arm.frames(zero)[0])
        if hand_mass_scale != 1:
            wrist_hand = arm.tree.poses(arm.tcp_link)[0]["r_mount_neck"]
            m, c, _ = arm.tree.aggregate("r_mount_neck")
            delta_mass = m * (hand_mass_scale - 1)
            c = wrist_hand[:3, :3] @ c + wrist_hand[:3, 3]
            self.moving_com[-1] = (self.moving_mass[-1] * self.moving_com[-1] + delta_mass * c) / (
                self.moving_mass[-1] + delta_mass
            )
            self.moving_mass[-1] += delta_mass
            mass += delta_mass
        self.mass_kg = mass
        self.zero_com = self.com(zero)
        if held_positions:
            static_mass, held_center, _ = arm.tree.aggregate("pelvis", held_positions)
            self.static_moment += static_mass * (torso[:3, :3].T @ (held_center - center))
        if reference_q is not None:
            self.zero_com = self.com(reference_q)

    def moment(self, frames):
        centers = np.einsum("nij,nj->ni", frames[:, :3, :3], self.moving_com) + frames[:, :3, 3]
        return self.moving_mass @ centers

    def com(self, q, frames=None):
        F = self.arm.frames(q)[0] if frames is None else frames
        return (self.static_moment + self.moment(F)) / self.mass_kg

    def metrics(self, q, frames=None):
        xy = self.com(q, frames)[:2]
        delta = xy - self.zero_com[:2]
        margin = np.min(-self.edges[:, :2] @ xy - self.edges[:, 2])
        return xy, delta, float(np.linalg.norm(delta)), float(margin)
