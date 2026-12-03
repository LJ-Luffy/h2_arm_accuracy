"""Compiled seven-link URDF chain; fixed payloads aggregated once at startup.

Gravity is the static recursive Newton–Euler result, expressed in torso axes.
All inertial parameters come from the existing URDFTree parser, not a fitted plant.
"""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from h2_accuracy.urdf_dynamics import URDFTree, origin, numbers
from h2_accuracy.kinematics import urdf_chain

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "assets/h2_wuji2/H2_wuji_hand2_rigid.urdf"
TCP = "right_wrist_yaw_link"
TAU_MAX = np.array([130.0, 60.0, 60.0, 60.0, 60.0, 10.0, 10.0])


def vector(x, size=7):
    x = np.asarray(x, dtype=float)
    if x.shape != (size,) or not np.isfinite(x).all():
        raise ValueError(f"Expected {size} finite values")
    return x


class ArmKinematics:
    def __init__(self, source=MODEL, tcp_link=TCP):
        self.tree = tree = URDFTree(source)
        chain = urdf_chain(source, tip=TCP)
        self.names = [j["name"] for j in chain]
        self.links = [j["child"] for j in chain]
        self.origins = [origin(tree.parent[n].find("origin")) for n in self.links]
        self.axes = np.array(
            [numbers(tree.parent[n].find("axis").get("xyz")) for n in self.links]
        )
        self.lower = np.array([j["limits"]["lower"] for j in chain])
        self.upper = np.array([j["limits"]["upper"] for j in chain])
        self.tcp_link = tcp_link
        # All descendants in this model are rigid. Reject articulated fingers.
        poses, _, ancestors = tree.poses(TCP)
        if tcp_link not in poses or ancestors[tcp_link]:
            raise ValueError("tcp_link must be wrist or its rigid descendant")
        self.tcp_offset = poses[tcp_link]
        mass, com, inertia = [], [], []
        for link in self.links:
            local, _, anc = tree.poses(link)
            bodies = [(tree.inertias[n], T) for n, T in local.items() if not anc[n]]
            m = sum(v[0] for v, _ in bodies)
            c = sum(v[0] * (T[:3, :3] @ v[1] + T[:3, 3]) for v, T in bodies) / m
            I = np.zeros((3, 3))
            for (mi, ci, ii), T in bodies:
                d = T[:3, :3] @ ci + T[:3, 3] - c
                I += T[:3, :3] @ ii @ T[:3, :3].T + mi * (
                    d @ d * np.eye(3) - np.outer(d, d)
                )
            mass.append(m)
            com.append(c)
            inertia.append(I)
        self.mass, self.com, self.inertia = (
            np.array(mass),
            np.array(com),
            np.array(inertia),
        )
        self.mask = np.tri(7, dtype=float)  # body i affected by joint j <= i

    def frames(self, q):
        q = vector(q)
        T = np.eye(4)
        frames = []
        p = []
        a = []
        rotations = Rotation.from_rotvec(self.axes * q[:, None]).as_matrix()
        for O, axis, R in zip(self.origins, self.axes, rotations):
            T = T @ O
            p.append(T[:3, 3].copy())
            a.append(T[:3, :3] @ axis)
            T[:3, :3] = T[:3, :3] @ R
            frames.append(T.copy())
        return np.array(frames), np.array(p), np.array(a)

    def fk(self, q):
        return self.frames(q)[0][-1] @ self.tcp_offset

    def jacobian(self, q):
        F, p, a = self.frames(q)
        T = F[-1] @ self.tcp_offset
        return np.vstack((np.cross(a, T[:3, 3] - p).T, a.T))

    def gravity(self, q, gravity=(0.0, 0.0, -9.81)):
        F, p, a = self.frames(q)
        c = np.einsum("nij,nj->ni", F[:, :3, :3], self.com) + F[:, :3, 3]
        J = (
            np.cross(a[None, :, :], c[:, None, :] - p[None, :, :])
            * self.mask[:, :, None]
        )
        return -np.einsum("ijk,ik->j", J, self.mass[:, None] * vector(gravity, 3))

    def mass_matrix(self, q, armature=None):
        F, p, a = self.frames(q)
        c = np.einsum("nij,nj->ni", F[:, :3, :3], self.com) + F[:, :3, 3]
        jv = (
            np.cross(a[None, :, :], c[:, None, :] - p[None, :, :])
            * self.mask[:, :, None]
        )
        jw = a[None, :, :] * self.mask[:, :, None]
        iw = F[:, :3, :3] @ self.inertia @ F[:, :3, :3].transpose(0, 2, 1)
        M = np.einsum("ijk,ilk,i->jl", jv, jv, self.mass) + np.einsum(
            "ijk,ikm,ilm->jl", jw, iw, jw
        )
        return M if armature is None else M + np.diag(vector(armature))

    def quality(self, q):
        J = self.jacobian(q)
        # Dimensionless after translational rows / characteristic arm length.
        s = np.linalg.svd(np.vstack((J[:3] / 0.5, J[3:])), compute_uv=False)
        return {
            "manipulability": float(np.prod(s)),
            "sigma_min": float(s[-1]),
            "limit_margin_deg": float(
                np.rad2deg(np.minimum(q - self.lower, self.upper - q).min())
            ),
        }
