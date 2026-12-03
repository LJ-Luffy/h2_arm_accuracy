"""URDF rigid-body math. Only numpy/scipy; SI units and column-vector poses.

Inertia tensors are about each COM, expressed in the link frame. No mesh-derived
mass, diagonal approximation, engine import, or numerical differentiation.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


def numbers(text, n=3):
    values = np.array(str(text).split(), dtype=float)
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError(f'Expected {n} finite numbers: {text}')
    return values


def origin(element):
    T = np.eye(4)
    if element is not None:
        T[:3, 3] = numbers(element.get('xyz', '0 0 0'))
        T[:3, :3] = Rotation.from_euler('xyz', numbers(element.get('rpy', '0 0 0'))).as_matrix()
    return T


def inertial(link):
    element = link.find('inertial')
    if element is None:
        return 0., np.zeros(3), np.zeros((3, 3))
    T = origin(element.find('origin'))
    mass = float(element.find('mass').get('value'))
    i = element.find('inertia')
    a, b, c, d, e, f = [float(i.get(k, '0')) for k in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')]
    I = np.array([[a, d, e], [d, b, f], [e, f, c]])
    if not np.isfinite(mass) or mass < 0 or not np.isfinite(I).all():
        raise ValueError(f'Invalid inertia on {link.get("name")}')
    eigen = np.linalg.eigvalsh(I)
    if mass > 0 and (eigen[0] <= 0 or eigen[2] > eigen[0] + eigen[1] + 1e-12):
        raise ValueError(f'Nonphysical inertia on {link.get("name")}')
    return mass, T[:3, 3], T[:3, :3] @ I @ T[:3, :3].T


class URDFTree:
    def __init__(self, source):
        self.root = ET.parse(source).getroot() if isinstance(source, (str, Path)) else source
        self.links = {e.get('name'): e for e in self.root.findall('link')}
        self.children = {name: [] for name in self.links}
        self.parent = {}
        names = set()
        for j in self.root.findall('joint'):
            p, c = j.find('parent').get('link'), j.find('child').get('link')
            if p not in self.links or c not in self.links or c in self.parent or j.get('name') in names:
                raise ValueError('Invalid URDF tree')
            names.add(j.get('name'))
            self.children[p].append(j)
            self.parent[c] = j
        self.inertias = {n: inertial(e) for n, e in self.links.items()}

    def poses(self, base, positions=None):
        positions = positions or {}
        if any(not np.isfinite(v) for v in positions.values()):
            raise ValueError('Joint positions must be finite')
        poses, axes, ancestors = {base: np.eye(4)}, {}, {base: []}
        def visit(parent):
            for j in self.children[parent]:
                name, child, kind = j.get('name'), j.find('child').get('link'), j.get('type')
                if child in poses:
                    raise ValueError('Cyclic URDF')
                T = poses[parent] @ origin(j.find('origin'))
                active = []
                if kind in ('revolute', 'continuous'):
                    a = numbers(j.find('axis').get('xyz', '1 0 0'))
                    if not np.isclose(np.linalg.norm(a), 1, atol=1e-7, rtol=0):
                        raise ValueError(f'Invalid axis: {name}')
                    axes[name] = (T[:3, 3].copy(), T[:3, :3] @ a)
                    T[:3, :3] = T[:3, :3] @ Rotation.from_rotvec(a * positions.get(name, 0.)).as_matrix()
                    active = [name]
                elif kind != 'fixed':
                    raise ValueError(f'Unsupported joint type: {kind}')
                poses[child] = T
                ancestors[child] = ancestors[parent] + active
                visit(child)
        visit(base)
        return poses, axes, ancestors

    def aggregate(self, base, positions=None):
        """Exact composite mass, COM and inertia about COM, in base coordinates."""
        poses, _, _ = self.poses(base, positions)
        bodies = []
        for name, T in poses.items():
            m, c, I = self.inertias[name]
            if m:
                bodies.append((m, T[:3, :3] @ c + T[:3, 3], T[:3, :3] @ I @ T[:3, :3].T))
        mass = sum(b[0] for b in bodies)
        if not mass:
            return 0., np.zeros(3), np.zeros((3, 3))
        com = sum(m*c for m, c, I in bodies) / mass
        inertia = np.zeros((3, 3))
        for m, c, I in bodies:
            d = c-com
            inertia += I + m*(np.dot(d, d)*np.eye(3) - np.outer(d, d))
        return mass, com, inertia

    def gravity(self, base, positions, joint_names, gravity=(0, 0, -9.81)):
        """Holding torque -sum(J_com.T @ m*g), same sign as MuJoCo qfrc_bias.

        gravity is expressed in base coordinates (rotate world gravity into the
        torso frame for a tilted torso). All unprovided joints are at zero.
        """
        g = np.asarray(gravity, dtype=float)
        if g.shape != (3,) or not np.isfinite(g).all():
            raise ValueError('gravity must be three finite values')
        poses, axes, ancestors = self.poses(base, positions)
        index = {name: i for i, name in enumerate(joint_names)}
        tau = np.zeros(len(joint_names))
        for name, T in poses.items():
            mass, c, _ = self.inertias[name]
            com = T[:3, :3] @ c + T[:3, 3]
            for joint in ancestors[name]:
                if joint in index:
                    p, axis = axes[joint]
                    tau[index[joint]] -= np.cross(axis, com-p) @ (mass*g)
        return tau
