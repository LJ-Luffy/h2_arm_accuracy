"""Conservative OBB separating-axis clearance and explicit hypothetical cameras.

URDF collision boxes are mesh AABBs from stage A. Positive SAT gap is a lower
bound on Euclidean clearance. Adjacent shoulder/torso housing overlap is exempt;
all downstream arm and hand boxes are tested against torso/head/pelvis/legs.
This is a planning proxy, not certification of hardware or optical visibility.
"""

import numpy as np
from h2_accuracy.urdf_dynamics import origin, numbers
from .model import vector


def box_gap(a, b):
    ca, ra, ha = a
    cb, rb, hb = b
    axes = np.concatenate(
        (ra.T, rb.T, np.cross(ra.T[:, None], rb.T[None, :]).reshape(-1, 3))
    )
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1e-10] / lengths[lengths > 1e-10, None]
    gaps = abs(axes @ (ca - cb)) - abs(axes @ ra) @ ha - abs(axes @ rb) @ hb
    return float(gaps.max())


def ray_box(camera, point, box):
    c, r, h = box
    a = r.T @ (camera - c)
    d = r.T @ (point - camera)
    t0, t1 = 0.0, 0.995  # exclude contact at the marker itself
    for x, v, s in zip(a, d, h):
        if abs(v) < 1e-12:
            if abs(x) > s:
                return False
        else:
            lo, hi = sorted(((-s - x) / v, (s - x) / v))
            t0 = max(t0, lo)
            t1 = min(t1, hi)
            if t0 > t1:
                return False
    return True


class SafetyGeometry:
    def __init__(self, arm):
        self.arm = arm
        tree = arm.tree
        P = tree.poses("pelvis")[0]
        base = np.linalg.inv(P["torso_link"])
        self.static = []
        self.body_names = []
        for name in tree.links:
            if (
                name == "torso_link"
                or name == "pelvis"
                or name.startswith(
                    ("head_", "left_hip_", "right_hip_", "left_knee_", "right_knee_")
                )
            ):
                for box in self._boxes(name, base @ P[name]):
                    self.static.append(box)
                    self.body_names.append(name)
        self.moving = []
        for i, link in enumerate(arm.links):
            poses, _, anc = tree.poses(link)
            for name, T in poses.items():
                if not anc[name]:
                    for box in self._boxes(name, T):
                        self.moving.append((i, name, box))

    def _boxes(self, name, T):
        for c in self.arm.tree.links[name].findall("collision"):
            b = c.find("geometry/box")
            if b is not None:
                B = T @ origin(c.find("origin"))
                yield B[:3, 3], B[:3, :3], numbers(b.get("size")) / 2

    def moving_boxes(self, q):
        F, _, _ = self.arm.frames(q)
        return [
            (i, n, (F[i, :3, :3] @ c + F[i, :3, 3], F[i, :3, :3] @ r, h))
            for i, n, (c, r, h) in self.moving
        ]

    def clearance(self, q):
        boxes = self.moving_boxes(q)
        gaps = [
            box_gap(b, s)
            for i, _, b in boxes
            for n, s in zip(self.body_names, self.static)
            if not (i < 2 and n == "torso_link")
        ]
        # Nonadjacent arm versus hand; adjacent link collision proxies overlap.
        gaps += [
            box_gap(b, c) for i, _, b in boxes for j, _, c in boxes if i <= 2 and j >= 5
        ]
        return min(gaps)

    def camera_visibility(self, q, offset, cameras, markers):
        T = self.arm.fk(q) @ offset
        points = np.asarray(markers) @ T[:3, :3].T + T[:3, 3]
        boxes = self.static + [b for _, _, b in self.moving_boxes(q)]
        visible = []
        for camera in cameras:
            c = vector(camera["position_m"], 3)
            aim = vector(camera["look_at_m"], 3)
            z = (aim - c) / np.linalg.norm(aim - c)
            x = np.cross(z, [0, 0, 1])
            x /= np.linalg.norm(x)
            y = np.cross(x, z)
            rays = points - c
            depth = rays @ z
            fov = np.deg2rad(camera["fov_deg"]) / 2
            inside = (
                (depth > 0)
                & (abs(rays @ x) < depth * np.tan(fov[0]))
                & (abs(rays @ y) < depth * np.tan(fov[1]))
            )
            visible.append(
                [
                    bool(ok and not any(ray_box(c, p, b) for b in boxes))
                    for ok, p in zip(inside, points)
                ]
            )
        return np.array(visible)
