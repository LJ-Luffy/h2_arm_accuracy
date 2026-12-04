"""Conservative OBB separating-axis clearance and explicit hypothetical cameras.

URDF collision boxes are mesh AABBs from stage A. Positive SAT gap is a lower
bound on Euclidean clearance. Adjacent shoulder/torso housing overlap is exempt;
all downstream arm and hand boxes are tested against torso/head/pelvis/legs.
This is a planning proxy, not certification of hardware or optical visibility.
"""

import json
import numpy as np
import yaml
from h2_accuracy.kinematics import read_offset
from h2_accuracy.stl_utils import stl_triangles
from h2_accuracy.urdf_dynamics import origin, numbers
from .model import ROOT, vector
from .standing import StandingGeometry, bench_box

MOUNT_CONFIG = ROOT / 'config/mount_and_markers.yaml'
CAMERAS_CONFIG = ROOT / 'config/cameras_sim.yaml'
MAX_CAMERA_INCIDENCE_DEG = 60.
# Ø15 mm spheres with a 32.31 mm shortest CAD edge: 20.25 mm equivalent
# projected center separation leaves 5.25 mm after subtracting one diameter.
MIN_CAMERA_SEPARATION_DIAMETERS = 1.35
MARKER_PAIRS = np.triu_indices(4, k=1)


def load_optics():
    """Return the configured offset, camera poses and marker centres in RB axes."""
    _, offset = read_offset(MOUNT_CONFIG)
    markers = yaml.safe_load(MOUNT_CONFIG.read_text())['marker_geometry']
    cameras = yaml.safe_load(CAMERAS_CONFIG.read_text())['cameras']
    return offset, cameras, np.array([markers[f'M{i}']['rb_m'] for i in range(1, 5)])


def angle_deg(a, b):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1),
                                np.sum(a * b, axis=-1)))


def camera_axes(camera):
    center = vector(camera["position_m"], 3)
    forward = vector(camera["look_at_m"], 3) - center
    distance = np.linalg.norm(forward)
    if distance <= 1e-12:
        raise ValueError("Camera position and aim coincide")
    forward /= distance
    up = [0, 0, 1] if abs(forward[2]) < .999 else [0, 1, 0]
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return center, np.array([right, np.cross(right, forward), forward])


def marker_projection(points, center, axes, diameters):
    """Smallest pairwise angular gap divided by the larger apparent diameter."""
    camera_points = (points - center) @ axes.T
    depth = camera_points[:, 2]
    if np.any(depth <= 0):
        return 0.
    image_rays = camera_points / depth[:, None]  # pinhole (u, v, 1), focal length 1
    i, j = MARKER_PAIRS
    gaps_rad = np.deg2rad(angle_deg(image_rays[i], image_rays[j]))
    angular_diameter = diameters / depth
    return float(np.min(gaps_rad / np.maximum(angular_diameter[i], angular_diameter[j])))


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
    t0, t1 = 0.0, 1 - 1e-8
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
    def __init__(self, arm, held_positions=None, *, reference_q=None):
        self.arm = arm
        tree = arm.tree
        P = tree.poses("pelvis", held_positions)[0]
        base = np.linalg.inv(P["torso_link"])
        self.static = []
        self.body_names = []
        for name in tree.links:
            if (
                name == "torso_link"
                or name == "pelvis"
                or name.startswith(
                    ("head_", "waist_", "left_", "right_hip_", "right_knee_", "right_ankle_")
                )
            ):
                for box in self._boxes(name, base @ P[name]):
                    self.static.append(box)
                    self.body_names.append(name)
        self.standing = StandingGeometry(arm, held_positions=held_positions, reference_q=reference_q)
        self.static.append(bench_box(self.standing.torso_height_m))
        self.body_names.append("lab_bench_top")
        self.optical_surfaces = {}
        for name in ('wrist_clamp', 'marker_holder'):
            triangles = stl_triangles(ROOT / 'models/bracket' / f'{name}.stl')
            lo, hi = triangles.min(axis=1), triangles.max(axis=1)
            bottom, top = lo.min(axis=0), hi.max(axis=0)
            bound = ((bottom + top) / 2, np.eye(3), (top - bottom) / 2)
            self.optical_surfaces[name] = (triangles, lo, hi, bound)
        assembly = json.loads((ROOT / 'models/bracket/assembly.json').read_text())
        self.cable_exits = [((lo + hi) / 2, np.eye(3), (hi - lo) / 2) for lo, hi
                            in np.asarray(assembly.get('cable_exit_proxy_bounds_wrist_m', [])).reshape(-1, 2, 3)]
        self.marker_radii = np.array([
            float(tree.links[f'marker_M{i}'].find('collision/geometry/sphere').get('radius'))
            for i in range(1, 5)
        ])
        self.moving = []
        for i, link in enumerate(arm.links):
            poses, _, anc = tree.poses(link)
            for name, T in poses.items():
                if not anc[name]:
                    for box in self._boxes(name, T):
                        self.moving.append((i, name, box))
        pivot_distances = np.r_[0., np.cumsum([np.linalg.norm(T[:3, 3]) for T in arm.origins[1:]])]
        radii = np.array([pivot_distances[i] + np.linalg.norm(c) + np.linalg.norm(h)
                          for i, _, (c, _, h) in self.moving] + [0.] * len(self.static))
        self.motion_radius_m = float(radii.max())
        count = len(self.moving)
        pairs = [(k, count + s) for k, (i, _, _) in enumerate(self.moving)
                 for s, name in enumerate(self.body_names) if not (i < 2 and name == 'torso_link')]
        pairs += [(k, l) for k, (i, _, _) in enumerate(self.moving)
                  for l, (j, _, _) in enumerate(self.moving)
                  if (i <= 2 and j >= 5) or (i == 3 and j == 6)]
        self.clearance_pairs = np.array(pairs).T
        self.pair_motion_radii = radii[self.clearance_pairs].sum(axis=0)

    def _boxes(self, name, T):
        for c in self.arm.tree.links[name].findall("collision"):
            b = c.find("geometry/box")
            sphere=c.find("geometry/sphere")
            if b is not None or sphere is not None:
                B = T @ origin(c.find("origin"))
                yield B[:3, 3], B[:3, :3], (numbers(b.get("size")) / 2 if b is not None else np.full(3,float(sphere.get("radius"))))

    def moving_boxes(self, q, frames=None):
        F = self.arm.frames(q)[0] if frames is None else frames
        return [
            (i, n, (F[i, :3, :3] @ c + F[i, :3, 3], F[i, :3, :3] @ r, h))
            for i, n, (c, r, h) in self.moving
        ]

    def _separations(self, q, frames):
        boxes = self.moving_boxes(q, frames)
        values=[b for _,_,b in boxes]+self.static
        left, right = self.clearance_pairs
        centers=np.array([b[0] for b in values]);rotations=np.array([b[1] for b in values]);halves=np.array([b[2] for b in values])
        ra,rb=rotations[left],rotations[right]
        axes=np.concatenate((ra.transpose(0,2,1),rb.transpose(0,2,1),
            np.cross(ra.transpose(0,2,1)[:,:,None],rb.transpose(0,2,1)[:,None,:]).reshape(-1,9,3)),axis=1)
        lengths=np.linalg.norm(axes,axis=2);axes/=np.maximum(lengths[:,:,None],1e-15)
        gaps=abs(np.einsum('nij,nj->ni',axes,centers[left]-centers[right]))
        gaps-=np.sum(abs(axes@ra)*halves[left,None,:],axis=2)
        gaps-=np.sum(abs(axes@rb)*halves[right,None,:],axis=2)
        gaps[lengths<1e-10]=-np.inf
        return gaps.max(axis=1)

    def clearance(self, q, frames=None):
        return float(self._separations(q, frames).min())

    def swept_clearance(self, q, frames, half_interval_rad):
        """Sampled SAT gap and distance lower bound through the adjacent half interval."""
        gaps = self._separations(q, frames)
        return float(gaps.min()), float(np.min(gaps - half_interval_rad * self.pair_motion_radii))

    @staticmethod
    def marker_points(wrist, offset, markers):
        T = wrist @ offset
        return np.asarray(markers) @ T[:3, :3].T + T[:3, 3]

    def camera_observation_quality(self, q, offset, cameras, markers, *, frames=None):
        wrist = (self.arm.frames(q)[0] if frames is None else frames)[-1]
        normal = -wrist[:3, 1]
        points = self.marker_points(wrist, offset, markers)
        centroid = points.mean(axis=0)
        incidence, separation = [], []
        for camera in cameras:
            center, axes = camera_axes(camera)
            to_camera = center - centroid
            incidence.append(float(angle_deg(normal, to_camera)) if to_camera.any() else 180.)
            separation.append(marker_projection(points, center, axes, 2 * self.marker_radii))
        return dict(
            back_of_hand_y=float(normal[1]),
            back_of_hand_z=float(normal[2]),
            back_of_hand_elevation_deg=float(np.rad2deg(np.arctan2(normal[2], np.linalg.norm(normal[:2])))),
            back_of_hand_off_right_deg=float(angle_deg(normal, np.array([0, -1, 0]))),
            camera_incidence_deg=incidence,
            camera_2d_sep_diameters=separation,
            max_camera_incidence_deg=max(incidence),
            min_camera_2d_sep_diameters=min(separation),
        )

    def camera_visibility(self, q, offset, cameras, markers, *, frames=None):
        frames = self.arm.frames(q)[0] if frames is None else frames
        wrist = frames[-1]
        points = self.marker_points(wrist, offset, markers)
        boxes = self.static + [box for _, name, box in self.moving_boxes(q, frames)
                               if name not in self.optical_surfaces and not name.startswith('marker_M')]
        centers, axes, halves = (np.array(values) for values in zip(*boxes))

        visible = []
        for camera in cameras:
            c, (x, y, z) = camera_axes(camera)
            rays = points - c
            depth = rays @ z
            fov = np.deg2rad(camera["fov_deg"]) / 2
            inside = (
                (depth > 0)
                & (abs(rays @ x) < depth * np.tan(fov[0]))
                & (abs(rays @ y) < depth * np.tan(fov[1]))
            )
            local_camera = (c - wrist[:3, 3]) @ wrist[:3, :3]
            for index in np.flatnonzero(inside):
                ray = rays[index]
                endpoint = points[index] - self.marker_radii[index] * ray / np.linalg.norm(ray)
                if blocked_by_boxes(c, endpoint, centers, axes, halves):
                    inside[index] = False
                    continue
                local_end = (endpoint - wrist[:3, 3]) @ wrist[:3, :3]
                if any(ray_box(local_camera, local_end, box) for box in self.cable_exits):
                    inside[index] = False
                    continue
                if any(ray_box(local_camera, local_end, bound) and ray_triangles(local_camera, local_end, tri, lo, hi)
                       for tri, lo, hi, bound in self.optical_surfaces.values()):
                    inside[index] = False
                    continue
                segment = endpoint - c
                t = np.clip((points - c) @ segment / (segment @ segment), 0, 1)
                distances = np.linalg.norm(c + t[:, None] * segment - points, axis=1)
                distances[index] = np.inf
                inside[index] = np.all(distances > self.marker_radii)
            visible.append(inside)
        return np.array(visible)


def blocked_by_boxes(start, end, centers, axes, halves):
    """The same segment/box slab test as ray_box, batched over the arm."""
    starts = np.einsum('nji,nj->ni', axes, start - centers)
    directions = np.einsum('nji,j->ni', axes, end - start)
    parallel = abs(directions) < 1e-12
    safe = np.where(parallel, 1., directions)
    low = (-halves - starts) / safe
    high = (halves - starts) / safe
    entering = np.where(parallel, -np.inf, np.minimum(low, high)).max(axis=1)
    leaving = np.where(parallel, np.inf, np.maximum(low, high)).min(axis=1)
    outside = np.any(parallel & (abs(starts) > halves), axis=1)
    return bool(np.any(~outside & (np.maximum(entering, 0) <= np.minimum(leaving, 1 - 1e-8))))


def ray_triangles(start, end, triangles, lo=None, hi=None):
    """Finite Möller–Trumbore ray, both sides; metres, no external dependency."""
    d=end-start
    # Reject individual triangle AABBs before intersection.
    if lo is None: lo=triangles.min(axis=1);hi=triangles.max(axis=1)
    t0=np.zeros(len(lo));t1=np.full(len(lo),1-1e-8)
    for k in range(3):
        if abs(d[k])<1e-12:
            t0=np.where((start[k]<lo[:,k])|(start[k]>hi[:,k]),2,t0)
        else:
            a=(lo[:,k]-start[k])/d[k];b=(hi[:,k]-start[k])/d[k]
            t0=np.maximum(t0,np.minimum(a,b));t1=np.minimum(t1,np.maximum(a,b))
    tri=triangles[t0<=t1]
    if not len(tri): return False
    e1=tri[:,1]-tri[:,0];e2=tri[:,2]-tri[:,0]
    h=np.cross(d,e2);det=np.einsum('ij,ij->i',e1,h)
    good=abs(det)>1e-14
    inv=np.zeros(len(det));inv[good]=1/det[good]
    s=start-tri[:,0];u=np.einsum('ij,ij->i',s,h)*inv
    cross=np.cross(s,e1);v=cross@d*inv
    t=np.einsum('ij,ij->i',e2,cross)*inv
    return bool(np.any(good&(u>=0)&(v>=0)&(u+v<=1)&(t>1e-8)&(t<1-1e-8)))
