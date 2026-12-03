#!/usr/bin/env python3
"""从 Wuji 原始 STL 的 Z 截面识别转接盘，保留闭合颈段并导出质量属性。"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull, distance
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from h2_accuracy.urdf_dynamics import URDFTree

WUJI = ROOT / "models/wuji_hand2"
H2_WRIST = ROOT / "models/h2/meshes/right_wrist_yaw_link.stl"
OUTPUT = ROOT / "models/assembled"


def profile(mesh, levels_mm):
    rows = []
    for z in levels_mm:
        xy = trimesh.intersections.mesh_plane(
            mesh, [0., 0., 1.], [0., 0., z / 1000]
        ).reshape(-1, 3)[:, :2] * 1000
        if len(xy):
            hull = xy[ConvexHull(xy).vertices]
            rows.append(dict(z_mm=z, spans_xy_mm=np.ptp(hull, axis=0).tolist(),
                             max_feret_mm=float(distance.pdist(hull).max())))
    return rows


def mating_plane(flange):
    # The nominal Ø60 band ends at the only abrupt change near the flat top.
    initial = profile(flange, np.arange(-7.875, -.1, .25))
    transition = [(a, b) for a, b in zip(initial[:-1], initial[1:])
                  if max(a["spans_xy_mm"]) < 40 < min(b["spans_xy_mm"])]
    if len(transition) != 1:
        raise ValueError("Expected one flange step in the r_mount profile")
    (a, b), = transition
    z = flange.triangles[:, :, 2] * 1000
    plane = np.median(z, axis=1)
    faces = (np.ptp(z, axis=1) < .00003) & (plane > a["z_mm"]) & (plane < b["z_mm"])
    if not faces.any():
        raise ValueError("No planar mating faces at the flange step")
    return float(np.round(np.average(plane[faces], weights=flange.area_faces[faces]), 3))


def wrist_face(mesh):
    xyz = mesh.vertices
    end = xyz[:, 0].max()
    yz = xyz[(xyz[:, 0] > end - .0002) &
             (abs(np.linalg.norm(xyz[:, 1:], axis=1) - .007) < .0002), 1:]
    # Fit the circular edge of the central opening in the plane normal to X.
    fit = np.linalg.lstsq(
        np.column_stack((2 * yz, np.ones(len(yz)))), np.sum(yz**2, axis=1), rcond=None
    )[0]
    center = fit[:2]
    radii = np.linalg.norm(yz - center, axis=1)
    if len(yz) < 12 or np.ptp(radii) > 1e-5:
        raise ValueError("H2 wrist opening was not identified")
    return [float(end), *center.tolist()], float(radii.mean() * 2000)


def inspect(output=OUTPUT):
    stock_path = WUJI / "vendor/meshes/right/r_mount.STL"
    lock = json.loads((WUJI / "source_manifest.json").read_text())
    expected = next(item["sha256"] for item in lock["files"]
                    if item["path"] == "meshes/right/r_mount.STL")
    digest = hashlib.sha256(stock_path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("r_mount.STL checksum mismatch")
    stock = trimesh.load_mesh(stock_path)
    neck, flange = sorted(stock.split(only_watertight=False),
                          key=lambda part: part.bounds[1, 2])
    if not all(part.is_volume for part in (stock, neck, flange)):
        raise ValueError("Expected two closed, consistently oriented solids")
    cut = mating_plane(flange)
    precise = profile(stock, np.r_[np.arange(-41.75, 0., .25), cut + np.array([-.02, -.01, .01, .02])])
    # The flange's recessed boss is in the same connected solid as the disc.
    # Removing that solid preserves the independent neck and its original bores.
    # Snap only micron-scale deviations in the neck's mating-plane triangles.
    if not 0 <= neck.bounds[1, 2] * 1000 - cut < .005:
        raise ValueError("Neck and flange mating planes disagree")
    vertices = neck.vertices.copy()
    vertices[vertices[:, 2] * 1000 >= cut - .00002, 2] = cut / 1000
    neck.vertices = vertices
    if not neck.is_volume:
        raise ValueError("Neck must remain watertight after removing the flange")
    full_mass = URDFTree(WUJI / "source/right.urdf").inertias["r_mount"][0]
    mass = full_mass * neck.volume / stock.volume
    face_center, face_bore = wrist_face(trimesh.load_mesh(H2_WRIST))
    cut_section, = profile(neck, [cut - .001])
    flange_section, = profile(flange, [cut + 1.])
    if not np.allclose(flange_section["spans_xy_mm"], 60, atol=.1):
        raise ValueError("Expected a nominal 60 mm flange")
    result = dict(
        source_sha256=digest, source_bounds_mm=(stock.bounds * 1000).tolist(),
        cut_z_mm=cut, section_profile=sorted(precise, key=lambda row: row["z_mm"]),
        outer_flange=dict(nominal_diameter_mm=60., thickness_mm=-cut,
                          boss_end_z_mm=float(flange.bounds[0, 2] * 1000),
                          band_section=flange_section),
        neck=dict(mesh_file="r_mount_neck.stl", bounds_m=neck.bounds.tolist(),
                  axial_span_mm=float(neck.extents[2] * 1000), mating_section=cut_section,
                  source_volume_mm3=float(stock.volume * 1e9), volume_mm3=float(neck.volume * 1e9),
                  volume_fraction=float(neck.volume / stock.volume), source_mass_kg=full_mass,
                  estimated_mass_kg=float(mass), com_m=neck.center_mass.tolist(),
                  inertia_com_kg_m2=(neck.moment_inertia * mass / neck.volume).tolist()),
        h2_face_center_wrist_m=face_center, h2_face_bore_diameter_mm=face_bore,
    )
    output.mkdir(parents=True, exist_ok=True)
    neck.export(output / "r_mount_neck.stl")
    (output / "neck_cut.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    report = inspect(parser.parse_args().out)
    print(json.dumps({k: v for k, v in report.items() if k != "section_profile"}, indent=2))
