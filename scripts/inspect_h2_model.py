#!/usr/bin/env python3
"""Read-only inspection of an H2 URDF, its visual meshes and a bracket assembly."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from h2_accuracy.kinematics import (ArmModel, BASE, DESCRIPTION, HAND, WRIST,
                                    pose_fields, resolve_offset, urdf_chain)
from h2_accuracy.stl_utils import stl_stats


def vector(text):
    return [float(s) for s in text.split()]


def build_reference(path, mesh_dir):
    root = ET.parse(path)
    joints = urdf_chain(path)
    meshes = {}
    for link in [BASE] + [j['child'] for j in joints]:
        visual = root.find(f".//link[@name='{link}']/visual")
        mesh = visual.find('geometry/mesh')
        origin = visual.find('origin')
        name = Path(mesh.get('filename')).name
        meshes[link] = dict(
            file=name, visual_xyz_m=vector(origin.get('xyz')),
            visual_rpy_rad=vector(origin.get('rpy')), mesh_scale=vector(mesh.get('scale', '1 1 1')),
            **stl_stats(mesh_dir / name))
    for index, joint in enumerate(joints):
        if joint['type'] == 'revolute':
            joint['sdk_index'] = 22 + index
    return dict(source_urdf=str(path.resolve()), source_sha256=sha256(path.read_bytes()).hexdigest(),
                base_link=BASE, tcp_link=HAND, wrist_link=WRIST,
                units={'xyz': 'm', 'rpy': 'rad', 'limits': 'rad / N m / rad s^-1',
                       'mesh_coordinates': 'm in STL local frame, before visual origin'},
                joints=joints, visual_meshes=meshes)


def compare_models(path):
    reference = urdf_chain(path, 'pelvis', HAND)
    for name in ('H2.urdf', 'h2_jt128.urdf', 'h2_jt128_vendor.urdf'):
        other = path.parent / name
        candidate = urdf_chain(other, 'pelvis', HAND)
        print(f'{path.name} vs {name} (pelvis -> {HAND})')
        if candidate == reference:
            print('  all joint fields match')
        else:
            by_name = {j['name']: j for j in candidate}
            for j in reference:
                diff = by_name.get(j['name'], {})
                for key in j:
                    if j[key] != diff.get(key):
                        print(f"  {j['name']}.{key}: {j[key]} -> {diff.get(key)}")
            for j in candidate:
                if j['name'] not in {r['name'] for r in reference}:
                    print(f"  additional joint: {j['name']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--urdf', type=Path, default=DESCRIPTION / 'urdf/H2.urdf')
    p.add_argument('--mesh-dir', type=Path, help='default: <description>/meshes')
    p.add_argument('--compare', action='store_true', help='compare all 3 local URDFs')
    p.add_argument('--write-config', type=Path, help='write the extracted FK / geometry YAML')
    p.add_argument('--bracket-stl', type=Path)
    p.add_argument('--bracket-unit', choices=['m', 'mm'], help='native bracket STL units')
    p.add_argument('--offset', type=Path, help='assembly or direct offset YAML')
    p.add_argument('--write-offset', type=Path, help='write resolved T_tcp_rb YAML')
    args = p.parse_args()
    if args.bracket_stl and not args.bracket_unit:
        p.error('Specify --bracket-unit m or mm')
    if args.write_offset and not args.offset:
        p.error('--write-offset requires --offset')
    if args.offset and args.write_offset and args.offset.resolve() == args.write_offset.resolve():
        p.error('Use separate assembly input and resolved output paths')
    if args.offset:
        link, mat, report = resolve_offset(yaml.safe_load(args.offset.read_text()))
        result = dict(tcp_link=link, T_tcp_rb=pose_fields(mat))
        if report:
            result['marker_fit'] = report
        output = yaml.safe_dump(result, sort_keys=False)
        print(output)
        if args.write_offset:
            args.write_offset.write_text(output)

    ref = build_reference(args.urdf, args.mesh_dir or args.urdf.parent.parent / 'meshes')
    for j in ref['joints']:
        print(f"{j['name']:28s} {j['parent']} -> {j['child']}: {j['type']} "
              f"xyz(m)={j['xyz']} rpy(rad)={j['rpy']} axis={j.get('axis')} limits={j.get('limits')}")
    print('Visual STL local coordinates in millimetres')
    for link, geom in ref['visual_meshes'].items():
        print(link, ' '.join(f'{k}={np.round(np.array(geom[k])*1000, 3)}' for k in ('min','max','size')))
    print('T_torso_hand(q=0)\n', ArmModel(args.urdf).fk(np.zeros(7)))
    if args.bracket_stl:
        scale = {'m': 1.0, 'mm': 1e-3}[args.bracket_unit]
        print('Bracket STL in metres\n', yaml.safe_dump(stl_stats(args.bracket_stl, scale)))
    if args.compare:
        compare_models(args.urdf)
    if args.write_config:
        args.write_config.write_text(yaml.safe_dump(ref, sort_keys=False, default_flow_style=None, width=120))


if __name__ == '__main__':
    main()
