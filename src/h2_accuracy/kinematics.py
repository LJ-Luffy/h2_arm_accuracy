"""Column-vector transforms. T_A_B maps coordinates expressed in B into A."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / 'config/h2_right_arm_kinematics.yaml'
DESCRIPTION = Path('/home/nb2624/h2_nav/src/h2_description')
BASE = 'torso_link'
HAND = 'right_hand_link'
WRIST = 'right_wrist_yaw_link'


def _vector(value, size=3):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f'Expected {size} finite coordinates, got {value}')
    return a


def _xyz(element, key, default='0 0 0'):
    value = element.get(key, default) if element is not None else default
    return _vector(value.split()).tolist()


def urdf_chain(path, base=BASE, tip=HAND):
    root = ET.parse(path).getroot()
    by_child = {j.find('child').get('link'): j for j in root.findall('joint')}
    chain = []
    child = tip
    seen = set()
    while child != base:
        if child in seen or child not in by_child:
            raise ValueError(f'No continuous chain from {base} to {tip}')
        seen.add(child)
        j = by_child[child]
        parent = j.find('parent').get('link')
        origin = j.find('origin')
        joint = dict(name=j.get('name'), type=j.get('type'), parent=parent, child=child,
                     xyz=_xyz(origin, 'xyz'), rpy=_xyz(origin, 'rpy'))
        if joint['type'] != 'fixed':
            joint['axis'] = _xyz(j.find('axis'), 'xyz', '1 0 0')
            joint['limits'] = {k: float(v) for k, v in j.find('limit').attrib.items()}
        chain.append(joint)
        child = parent
    return chain[::-1]


def _pose(xyz, rot):
    mat = np.eye(4)
    mat[:3, 3] = xyz
    mat[:3, :3] = rot
    return mat


class ArmModel:
    """Right arm only, measured q in radians, parent-frame xyz in metres."""

    def __init__(self, path=None):
        self.path = Path(path or DEFAULT_MODEL)
        if self.path.suffix.lower() == '.urdf':
            self.joints = urdf_chain(self.path)
        else:
            self.joints = yaml.safe_load(self.path.read_text())['joints']
        parent = BASE
        self.joint_names = []
        self._chain = []
        for j in self.joints:
            if j['parent'] != parent or j['type'] not in ('fixed', 'revolute'):
                raise ValueError(f'Unsupported right arm chain at {j["name"]}')
            origin = _pose(_vector(j['xyz']), Rotation.from_euler('xyz', _vector(j['rpy'])).as_matrix())
            axis = None
            if j['type'] == 'revolute':
                axis = _vector(j['axis'])
                if not np.isclose(np.linalg.norm(axis), 1.0):
                    raise ValueError(f'Invalid axis for {j["name"]}')
                self.joint_names.append(j['name'])
            parent = j['child']
            self._chain.append((parent, origin, axis))
        if len(self.joint_names) != 7 or parent != HAND:
            raise ValueError('Expected seven revolute joints ending at right_hand_link')

    def fk(self, q, tcp_link=HAND):
        """Return T_torso_tcp for the selected URDF link origin."""
        angles = iter(_vector(q, 7))
        pose = np.eye(4)
        for link, origin, axis in self._chain:
            pose = pose @ origin
            if axis is not None:
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(axis * next(angles)).as_matrix()
            if link == tcp_link:
                return pose
        raise ValueError(f'Unknown TCP link {tcp_link}')

    def predict_rb(self, q, T_tcp_rb, tcp_link=HAND):
        return self.fk(q, tcp_link) @ T_tcp_rb


def parse_pose(spec):
    if not isinstance(spec, dict) or not {'xyz_m', 'quat_xyzw'} <= spec.keys():
        raise ValueError('Supply xyz_m and quat_xyzw for this transform')
    quat = _vector(spec['quat_xyzw'], 4)
    if not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-4):
        raise ValueError('Expected unit quaternion [x,y,z,w]')
    return _pose(_vector(spec['xyz_m']), Rotation.from_quat(quat).as_matrix())


def pose_fields(mat):
    return dict(xyz_m=mat[:3, 3].tolist(),
                quat_xyzw=Rotation.from_matrix(mat[:3, :3]).as_quat().tolist())


def fit_four_markers(markers):
    """Register corresponding rigid-body local sphere centres into CAD, all in metres."""
    if not isinstance(markers, dict) or len(markers) != 4:
        raise ValueError('Supply four labelled cad_m / rb_m marker centre pairs')
    cad = np.array([_vector(row['cad_m']) for row in markers.values()])
    rb = np.array([_vector(row['rb_m']) for row in markers.values()])
    cad0 = cad - cad.mean(axis=0)
    rb0 = rb - rb.mean(axis=0)
    for pts in (rb0, cad0):
        if np.linalg.matrix_rank(pts) < 2 or len(np.unique(pts, axis=0)) != 4:
            raise ValueError('Four distinct non-collinear marker centres are required')
    u, _, vt = np.linalg.svd(rb0.T @ cad0)
    fix = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    rot = vt.T @ fix @ u.T
    T_cad_rb = _pose(cad.mean(axis=0) - rot @ rb.mean(axis=0), rot)
    residuals = np.linalg.norm(rb0 @ rot.T - cad0, axis=1)
    report = dict(T_cad_rb=T_cad_rb.tolist(), T_rb_cad=np.linalg.inv(T_cad_rb).tolist(),
                  residuals_m=dict(zip(markers, residuals.tolist())),
                  rms_m=float(np.sqrt(np.mean(residuals ** 2))),
                  max_m=float(np.max(residuals)))
    return T_cad_rb, report


def resolve_offset(spec):
    link = spec.get('tcp_link')
    if link not in (HAND, WRIST):
        raise ValueError('tcp_link must name the wrist yaw or hand link')
    # Exactly one source avoids silently using a stale direct result over a CAD edit.
    if spec.get('T_tcp_rb') is not None:
        if any(spec.get(key) is not None for key in ('T_tcp_cad', 'T_cad_rb', 'markers')):
            raise ValueError('Choose a direct offset or a CAD assembly')
        return link, parse_pose(spec['T_tcp_rb']), {}
    mount = parse_pose(spec.get('T_tcp_cad'))
    markers = spec.get('markers')
    if markers is None:
        return link, mount @ parse_pose(spec.get('T_cad_rb')), {}
    if spec.get('T_cad_rb') is not None:
        raise ValueError('Choose fitted markers or T_cad_rb')
    T_cad_rb, report = fit_four_markers(markers)
    return link, mount @ T_cad_rb, report


def read_offset(path):
    link, mat, _ = resolve_offset(yaml.safe_load(Path(path).read_text()))
    return link, mat


def load_offset(path):
    return read_offset(path)[1]
