"""Column-vector transforms. T_A_B maps coordinates expressed in B into A."""
from pathlib import Path
from itertools import permutations
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / 'models/h2/kinematics.yaml'
DEFAULT_URDF = ROOT / 'models/h2/H2.urdf'
BASE = 'torso_link'
HAND = 'right_hand_link'
WRIST = 'right_wrist_yaw_link'


def _vector(value, size=3):
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Expected {size} finite coordinates, got {value}') from exc
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f'Expected {size} finite coordinates, got {value}')
    return a


def _xyz(element, key, default='0 0 0'):
    value = element.get(key, default) if element is not None else default
    return _vector(value.split()).tolist()


def urdf_chain(path, base=BASE, tip=None):
    root = ET.parse(path).getroot()
    if root.tag != 'robot':
        raise ValueError('URDF must have a robot root element')
    by_child, names = {}, set()
    for joint in root.findall('joint'):
        parent, child = joint.find('parent'), joint.find('child')
        name = joint.get('name')
        if (not name or name in names or parent is None or child is None
                or not parent.get('link') or not child.get('link')
                or child.get('link') in by_child):
            raise ValueError(f'URDF joint {name!r}: missing or duplicate name/parent/child')
        names.add(name)
        by_child[child.get('link')] = joint
    if tip is None:
        mounts = [link for link, joint in by_child.items()
                  if joint.get('type') == 'fixed' and joint.find('parent').get('link') == WRIST]
        if HAND in mounts or 'r_wrist' in mounts or 'r_mount' in mounts:
            tip = WRIST
        elif len(mounts) == 1:
            tip = mounts[0]  # H2 Plus mounts its palm as right_hand_C_MC.
        elif not mounts:
            tip = WRIST
        else:
            raise ValueError(f'Ambiguous fixed hand links on {WRIST}: {mounts}')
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
            limit = j.find('limit')
            if limit is None:
                raise ValueError(f'URDF joint {joint["name"]}: missing limit element')
            joint['limits'] = {k: float(v) for k, v in limit.attrib.items()}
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

    def __init__(self, path=None, *, tcp_link=None):
        self.path = Path(path or DEFAULT_URDF)
        self._urdf_tree = None
        if self.path.suffix.lower() == '.urdf':
            self.joints = urdf_chain(self.path, tip=tcp_link)
            from .urdf_dynamics import URDFTree
            self._urdf_tree = URDFTree(self.path)
        else:
            config = yaml.safe_load(self.path.read_text(encoding='utf-8'))
            if not isinstance(config, dict) or config.get('base_link', BASE) != BASE:
                raise ValueError(f'{self.path}: expected a model mapping with base_link={BASE}')
            self.joints = config.get('joints')
        if not isinstance(self.joints, list) or not self.joints:
            raise ValueError(f'{self.path}: expected a nonempty joints list')
        parent = BASE
        self.joint_names = []
        self._chain = []
        names, links = set(), {BASE}
        for j in self.joints:
            if (not isinstance(j, dict)
                    or not {'name', 'type', 'parent', 'child', 'xyz', 'rpy'} <= j.keys()
                    or any(not isinstance(j[k], str) or not j[k] for k in ('name', 'parent', 'child'))):
                raise ValueError('Each model joint needs name, type, parent, child, xyz and rpy')
            if j['name'] in names or j['child'] in links:
                raise ValueError(f'Duplicate joint name or cyclic link at {j["name"]}')
            names.add(j['name'])
            links.add(j['child'])
            if j['parent'] != parent or j['type'] not in ('fixed', 'revolute'):
                raise ValueError(f'Unsupported right arm chain at {j["name"]}')
            origin = _pose(_vector(j['xyz']), Rotation.from_euler('xyz', _vector(j['rpy'])).as_matrix())
            axis = None
            if j['type'] == 'revolute':
                axis = _vector(j.get('axis'))
                if not np.isclose(np.linalg.norm(axis), 1.0, rtol=0, atol=1e-7):
                    raise ValueError(f'Invalid axis for {j["name"]}')
                self.joint_names.append(j['name'])
            parent = j['child']
            self._chain.append((parent, origin, axis))
        if len(self.joint_names) != 7:
            raise ValueError('Expected seven revolute joints in the H2 right arm')
        last = self.joints[-1]
        if parent != WRIST and (last['type'] != 'fixed' or last['parent'] != WRIST):
            raise ValueError(f'Expected {WRIST} or its fixed hand mount as the tip')
        self.tip_link = parent
        if self._urdf_tree is None:
            if config.get('tcp_link', parent) != parent:
                raise ValueError('Model tcp_link does not match the last joint child')
            if tcp_link is not None and tcp_link != parent:
                raise ValueError('Select a URDF to export a different TCP link')

    @property
    def tcp_links(self):
        """Arm links and rigid descendant frames; articulated finger tips excluded."""
        result = [BASE] + [link for link, _, _ in self._chain]
        if self._urdf_tree is not None:
            def visit(parent):
                for joint in self._urdf_tree.children[parent]:
                    if joint.get('type') == 'fixed':
                        child = joint.find('child').get('link')
                        if child not in result:
                            result.append(child)
                        visit(child)
            visit(WRIST)
        return result

    def gravity_torque(self, q, gravity=(0, 0, -9.81), finger_q=None):
        """Exact URDF holding torque in Nm; finger_q is an optional joint-name map.

        At zero velocity this equals MuJoCo qfrc_bias, not the applied gravity
        torque (which has the opposite sign). YAML models lack inertial data.
        """
        if self._urdf_tree is None:
            raise ValueError('gravity_torque requires a URDF with inertial data')
        positions = dict(zip(self.joint_names, _vector(q, 7)))
        if finger_q is not None:
            allowed = {j.get('name') for j in self._urdf_tree.root.findall('joint')
                       if j.get('type') == 'revolute' and j.get('name').startswith('r_')}
            if not set(finger_q) <= allowed:
                raise ValueError('finger_q contains unknown or non-finger joints')
            positions.update(finger_q)
        return self._urdf_tree.gravity(BASE, positions, self.joint_names, gravity)

    def fk(self, q, tcp_link=None):
        """Return T_torso_tcp for the selected URDF link origin."""
        if tcp_link is None:
            tcp_link = self.tip_link
        if self._urdf_tree is not None and tcp_link in self.tcp_links:
            positions = dict(zip(self.joint_names, _vector(q, 7)))
            return self._urdf_tree.poses(BASE, positions)[0][tcp_link]
        angles = iter(_vector(q, 7))
        if tcp_link == BASE:
            return np.eye(4)
        pose = np.eye(4)
        for link, origin, axis in self._chain:
            pose = pose @ origin
            if axis is not None:
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(axis * next(angles)).as_matrix()
            if link == tcp_link:
                return pose
        raise ValueError(f'Unknown TCP link {tcp_link}')

    def predict_rb(self, q, T_tcp_rb, tcp_link=None):
        return self.fk(q, tcp_link) @ T_tcp_rb


def parse_pose(spec):
    if not isinstance(spec, dict) or not {'xyz_m', 'quat_xyzw'} <= spec.keys():
        raise ValueError('Supply xyz_m and quat_xyzw for this transform')
    quat = unit_quaternion(spec['quat_xyzw'])
    return _pose(_vector(spec['xyz_m']), Rotation.from_quat(quat).as_matrix())


def unit_quaternion(value, name='quaternion'):
    """Validate configured xyzw rotations; tolerate rounding, never silently fix scale."""
    quat = _vector(value, 4)
    if not np.isclose(np.linalg.norm(quat), 1.0, atol=1e-4, rtol=0):
        raise ValueError(f'{name}: expected unit quaternion [x,y,z,w]')
    return quat


def pose_fields(mat):
    return dict(xyz_m=mat[:3, 3].tolist(),
                quat_xyzw=Rotation.from_matrix(mat[:3, :3]).as_quat().tolist())


def fit_four_markers(markers):
    """Register corresponding rigid-body local sphere centres into CAD, all in metres."""
    if not isinstance(markers, dict) or len(markers) != 4:
        raise ValueError('Supply four labelled cad_m / rb_m marker centre pairs')
    if any(not isinstance(row, dict) or not {'cad_m', 'rb_m'} <= row.keys()
           for row in markers.values()):
        raise ValueError('Each labelled marker needs cad_m and rb_m XYZ coordinates')
    cad = np.array([_vector(row['cad_m']) for row in markers.values()])
    rb = np.array([_vector(row['rb_m']) for row in markers.values()])
    cad0 = cad - cad.mean(axis=0)
    rb0 = rb - rb.mean(axis=0)
    diagnostics = []
    singular_values = {}
    for frame, pts in [('rb', rb0), ('cad', cad0)]:
        singular = np.linalg.svd(pts, compute_uv=False)
        singular_values[frame] = singular.tolist()
        if (singular[0] < 1e-8 or singular[1] < singular[0] * 1e-5
                or len(np.unique(pts, axis=0)) != 4):
            raise ValueError('Four distinct non-collinear marker centres are required; geometry is collapsed or nearly collinear')
        if singular[2] < singular[0] * 1e-3:
            diagnostics.append(f'{frame}: coplanar/nearly coplanar markers; check sphere labels and out-of-plane accuracy')
    rb_dist = np.linalg.norm(rb[:, None] - rb[None, :], axis=2)
    cad_dist = np.linalg.norm(cad[:, None] - cad[None, :], axis=2)
    upper = np.triu_indices(4, 1)
    scale_ratio = float(np.median(cad_dist[upper] / rb_dist[upper]))
    pair_error = float(np.max(np.abs(cad_dist - rb_dist)))
    span = float(max(cad_dist.max(), rb_dist.max()))
    if abs(scale_ratio - 1) > .05:
        diagnostics.append('CAD/RB pair distances have different scales; check metres versus centimetres/millimetres and sphere labels')
    if pair_error > .02 * span:
        diagnostics.append('CAD/RB corresponding pair distances disagree by >2% of span; check sphere labels, units and measured centres')
    if span > 2 or span < .001:
        diagnostics.append('Unusual marker span for a hand bracket; all cad_m/rb_m coordinates must be in metres')
    symmetric = any(np.max(np.abs(rb_dist[np.ix_(p, p)] - rb_dist)) < .01 * rb_dist.max()
                    for p in permutations(range(4)) if p != (0, 1, 2, 3))
    if symmetric:
        diagnostics.append('Near-symmetric marker layout (pair-distance ambiguity within 1% of span); verify physical sphere labels independently')
    u, _, vt = np.linalg.svd(rb0.T @ cad0)
    fix = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    rot = vt.T @ fix @ u.T
    T_cad_rb = _pose(cad.mean(axis=0) - rot @ rb.mean(axis=0), rot)
    residuals = np.linalg.norm(rb0 @ rot.T - cad0, axis=1)
    report = dict(T_cad_rb=T_cad_rb.tolist(), T_rb_cad=np.linalg.inv(T_cad_rb).tolist(),
                  residuals_m=dict(zip(markers, residuals.tolist())),
                  rms_m=float(np.sqrt(np.mean(residuals ** 2))),
                  max_m=float(np.max(residuals)),
                  singular_values_m=singular_values,
                  scale_ratio_cad_to_rb=scale_ratio,
                  pair_distance_max_error_m=pair_error,
                  near_symmetric=bool(symmetric), warnings=diagnostics)
    if report['max_m'] > .02 * span and pair_error <= .02 * span:
        diagnostics.append('Rigid fit residual exceeds 2% of span despite matching distances; check mirrored axes or sphere labels')
    for message in diagnostics:
        warnings.warn(message, UserWarning, stacklevel=2)
    return T_cad_rb, report


def resolve_offset(spec, model=None):
    if not isinstance(spec, dict):
        raise ValueError('Offset YAML must contain a mapping with tcp_link and transform fields')
    link = spec.get('tcp_link')
    if not isinstance(link, str) or not link.strip():
        raise ValueError('tcp_link must name a link in the selected URDF')
    if model is not None and (link not in (WRIST, HAND, model.tip_link) or link not in model.tcp_links):
        raise ValueError(f'tcp_link must be {WRIST} or a legacy hand frame in {model.path}')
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


def read_offset(path, model=None):
    link, mat, _ = resolve_offset(yaml.safe_load(Path(path).read_text(encoding='utf-8-sig')), model)
    return link, mat


def load_offset(path):
    return read_offset(path)[1]
