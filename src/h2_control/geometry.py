"""Conservative OBB separating-axis clearance and explicit hypothetical cameras.

URDF collision boxes are mesh AABBs from stage A. Positive SAT gap is a lower
bound on Euclidean clearance. Adjacent shoulder/torso housing overlap is exempt;
all downstream arm and hand boxes are tested against torso/head/pelvis/legs.
This is a planning proxy, not certification of hardware or optical visibility.
"""

import numpy as np
from pathlib import Path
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
                    ("head_", "left_", "right_hip_", "right_knee_")
                )
            ):
                for box in self._boxes(name, base @ P[name]):
                    self.static.append(box)
                    self.body_names.append(name)
        self.optical_meshes = {}
        path=Path(__file__).resolve().parents[2]/'assets/bracket_cad/optical_surfaces.npz'
        with np.load(path) as f:
            self.optical_meshes={k:f[k].astype(float) for k in f.files}
        self.marker_radii=[float(tree.links[f'marker_M{i}'].find('collision/geometry/sphere').get('radius')) for i in range(1,5)]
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
            sphere=c.find("geometry/sphere")
            if b is not None or sphere is not None:
                B = T @ origin(c.find("origin"))
                yield B[:3, 3], B[:3, :3], (numbers(b.get("size")) / 2 if b is not None else np.full(3,float(sphere.get("radius"))))

    def moving_boxes(self, q):
        F, _, _ = self.arm.frames(q)
        return [
            (i, n, (F[i, :3, :3] @ c + F[i, :3, 3], F[i, :3, :3] @ r, h))
            for i, n, (c, r, h) in self.moving
        ]

    def clearance(self, q):
        boxes = self.moving_boxes(q)
        values=[b for _,_,b in boxes]+self.static
        pairs=[(k,len(boxes)+s) for k,(i,_,_) in enumerate(boxes)
               for s,n in enumerate(self.body_names) if not (i<2 and n=='torso_link')]
        pairs += [(k,l) for k,(i,_,_) in enumerate(boxes) for l,(j,_,_) in enumerate(boxes)
                  if (i<=2 and j>=5) or (i==3 and j==6)]
        left,right=np.array(pairs).T
        centers=np.array([b[0] for b in values]);rotations=np.array([b[1] for b in values]);halves=np.array([b[2] for b in values])
        ra,rb=rotations[left],rotations[right]
        axes=np.concatenate((ra.transpose(0,2,1),rb.transpose(0,2,1),
            np.cross(ra.transpose(0,2,1)[:,:,None],rb.transpose(0,2,1)[:,None,:]).reshape(-1,9,3)),axis=1)
        lengths=np.linalg.norm(axes,axis=2);axes/=np.maximum(lengths[:,:,None],1e-15)
        gaps=abs(np.einsum('nij,nj->ni',axes,centers[left]-centers[right]))
        gaps-=np.sum(abs(axes@ra)*halves[left,None,:],axis=2)
        gaps-=np.sum(abs(axes@rb)*halves[right,None,:],axis=2)
        gaps[lengths<1e-10]=-np.inf
        return float(gaps.max(axis=1).min())

    def camera_visibility(self, q, offset, cameras, markers):
        T = self.arm.fk(q) @ offset
        points = np.asarray(markers) @ T[:3, :3].T + T[:3, 3]
        boxes = self.static + [b for _, n, b in self.moving_boxes(q)
                               if n not in self.optical_meshes and not n.startswith('marker_M')]
        wrist=self.arm.frames(q)[0][-1]
        local_points=(points-wrist[:3,3])@wrist[:3,:3]
        surfaces=[(tri,tri.min(axis=1),tri.max(axis=1)) for tri in self.optical_meshes.values()]
        # CAD triangle rays preserve the clamp cavity and holder's open arms.
        def occluded(c,p,index):
            if any(ray_box(c,p,b) for b in boxes): return True
            lc=(c-wrist[:3,3])@wrist[:3,:3]
            if any(ray_triangles(lc,local_points[index],tri,lo,hi) for tri,lo,hi in surfaces): return True
            # Other physical markers can obscure the target marker.
            for j,other in enumerate(points):
                if j==index: continue
                d=p-c;t=np.clip((other-c)@d/(d@d),0,.995)
                if np.linalg.norm(c+t*d-other)<self.marker_radii[j]: return True
            return False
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
                    bool(ok and not occluded(c, p, index))
                    for index,(ok, p) in enumerate(zip(inside, points))
                ]
            )
        return np.array(visible)


def ray_triangles(start, end, triangles, lo=None, hi=None):
    """Finite Möller–Trumbore ray, both sides; metres, no external dependency."""
    d=end-start
    # Reject whole mesh and then individual triangle AABBs before intersection.
    if lo is None: lo=triangles.min(axis=1);hi=triangles.max(axis=1)
    t0=np.zeros(len(lo));t1=np.full(len(lo),.999)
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
    return bool(np.any(good&(u>=0)&(v>=0)&(u+v<=1)&(t>1e-8)&(t<.999)))
