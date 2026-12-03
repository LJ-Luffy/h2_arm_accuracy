#!/usr/bin/env python3
"""查看 H2 关节、四球偏移和手背侧螺丝孔。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from h2_accuracy.kinematics import (ArmModel, BASE, DEFAULT_MODEL, DEFAULT_URDF, ROOT,
                                    WRIST, pose_fields, resolve_offset, urdf_chain)
from h2_accuracy.stl_utils import stl_stats


OFFICIAL_COMMIT = '2ded279cfb3207d410b1ade88303e1a8971b0ac3'
OFFICIAL_SHA256 = 'ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571'
OFFICIAL_URL = (f'https://github.com/unitreerobotics/unitree_ros/blob/{OFFICIAL_COMMIT}'
                '/robots/h2_description/H2.urdf')
ASSEMBLY = ROOT / 'models/bracket/assembly.json'
OFFSET = ROOT / 'config/mount_and_markers.yaml'


def source_path(path):
    resolved = path.resolve()
    return str(resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else resolved)


def find_mesh_dir(path, explicit):
    if explicit is not None:
        if not explicit.is_dir():
            raise ValueError(f'--mesh-dir 目录不存在或不可用: {explicit}')
        return explicit
    folders = [path.parent / 'meshes']
    if path.parent.name == 'urdf':
        folders.append(path.parent.parent / 'meshes')
    return next((folder for folder in folders if folder.is_dir()), None)


def visual_meshes(path, joints, mesh_dir):
    root = ET.parse(path)
    meshes = {}
    for link in [BASE] + [j['child'] for j in joints]:
        visual = root.find(f".//link[@name='{link}']/visual")
        mesh = visual.find('geometry/mesh') if visual is not None else None
        if mesh is None:
            continue
        filename = Path(mesh.attrib['filename'])
        if filename.suffix.lower() != '.stl':
            print(f'跳过非 STL visual: {link} ({filename})')
            continue
        # Keep subfolders such as meshes/right_sharpa when using an external mesh root.
        parts = filename.parts
        if 'meshes' in parts:
            filename = Path(*parts[parts.index('meshes') + 1:])
        origin = visual.find('origin')
        origin_fields = origin.attrib if origin is not None else {}
        meshes[link] = dict(
            file=str(filename),
            visual_xyz_m=list(map(float, origin_fields.get('xyz', '0 0 0').split())),
            visual_rpy_rad=list(map(float, origin_fields.get('rpy', '0 0 0').split())),
            mesh_scale=list(map(float, mesh.get('scale', '1 1 1').split())),
            **stl_stats(mesh_dir / filename))
    return meshes


def build_reference(model, mesh_dir):
    path = model.path
    digest = sha256(path.read_bytes()).hexdigest()
    ref = dict(source_urdf=source_path(path), source_sha256=digest)
    if digest == OFFICIAL_SHA256:
        ref.update(source_url=OFFICIAL_URL, source_commit=OFFICIAL_COMMIT)
    joints = []
    sdk_index = 22
    for joint in model.joints:
        item = joint.copy()
        if item['type'] == 'revolute':
            item['sdk_index'] = sdk_index
            sdk_index += 1
        joints.append(item)
    ref.update(base_link=BASE, tcp_link=model.tip_link, wrist_link=WRIST,
               units={'xyz': 'm', 'rpy': 'rad', 'limits': 'rad / N m / rad s^-1',
                      'mesh_coordinates': 'm in STL local frame, before visual origin'},
               joints=joints, visual_meshes={})
    if mesh_dir is not None:
        ref['visual_meshes'] = visual_meshes(path, joints, mesh_dir)
        ref['visual_meshes_source'] = source_path(mesh_dir)
    return ref


def write_reference(ref, out, mesh_dir):
    # Preserve the measured reference when refreshing the bundled YAML without STL files.
    if (mesh_dir is None and out.resolve() == DEFAULT_MODEL and out.is_file()
            and ref['source_sha256'] == OFFICIAL_SHA256):
        previous = yaml.safe_load(out.read_text())
        if (isinstance(previous, dict) and previous.get('source_sha256') == OFFICIAL_SHA256
                and previous.get('visual_meshes')):
            ref['visual_meshes'] = previous['visual_meshes']
            if 'visual_meshes_source' in previous:
                ref['visual_meshes_source'] = previous['visual_meshes_source']
            print('保留内置 YAML 中已有的同版本 STL 尺寸参考。')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(ref, sort_keys=False, default_flow_style=None, width=120),
                   encoding='utf-8')


def bent_tip(model):
    q = np.zeros(len(model.joint_names))
    q[model.joint_names.index('right_wrist_pitch_joint')] = 0.5
    return model.fk(q)[:3, 3] * 1000


def compare_models(reference, paths):
    reference_tip = bent_tip(reference)
    for path in paths:
        candidate = ArmModel(path)
        try:
            left = urdf_chain(reference.path, 'pelvis')
            right = urdf_chain(path, 'pelvis')
            start = 'pelvis'
        except ValueError:
            # A stand-alone torso/arm URDF need not include the pelvis and waist.
            left, right, start = reference.joints, candidate.joints, BASE
        print(f'{reference.path} vs {path} ({start} -> {reference.tip_link} / {candidate.tip_link})')
        right_by_name = {j['name']: j for j in right}
        for joint in left:
            other = right_by_name.pop(joint['name'], None)
            if other is None:
                print(f"  missing joint: {joint['name']}")
                continue
            for key in joint.keys() | other.keys():
                if joint.get(key) != other.get(key):
                    print(f"  {joint['name']}.{key}: {joint.get(key)} -> {other.get(key)}")
        for name in right_by_name:
            print(f'  additional joint: {name}')
        if left == right:
            print('  all joint fields match')
        candidate_tip = bent_tip(candidate)
        delta = candidate_tip - reference_tip
        print('  right_wrist_pitch_joint = 0.5 rad, other q = 0, tip in torso_link (mm)')
        print(f'  reference={np.round(reference_tip, 3)}, candidate={np.round(candidate_tip, 3)}, '
              f'delta_xyz={np.round(delta, 3)}, |delta|={np.linalg.norm(delta):.2f} mm')


def show_assembly(path):
    assembly = json.loads(path.read_text())
    mount = next(row for row in assembly['candidates'] if row['id'] == assembly['selected_mount'])
    print(f"手背支架孔位 {mount['id']}，最大同轴残差 {max(mount['coaxial_residual_mm']):.3g} mm")
    for pair in mount['screw_pairs']:
        print(f"  {pair['id']}  支架 {pair['holder_hole_id']} ↔ 夹具 {pair['clamp_hole_id']}  "
              f"{np.round(np.array(pair['center_wrist_m']) * 1000, 3)} mm")
    for name, marker in assembly['markers'].items():
        print(f"  {name}  {np.round(np.array(marker['center_wrist_m']) * 1000, 3)} mm")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--urdf', type=Path, default=DEFAULT_URDF, help='默认使用官方 H2.urdf')
    p.add_argument('--tcp-link', help='导出旧模型时可显式使用 right_hand_link')
    p.add_argument('--mesh-dir', type=Path, help='URDF 的 STL 网格目录')
    p.add_argument('--assembly', type=Path, help='查看指定的装配 JSON')
    p.add_argument('--compare', type=Path, nargs='+', metavar='URDF',
                   help='compare each candidate URDF with --urdf at wrist pitch = 0.5 rad')
    p.add_argument('--write-config', type=Path, help='write the extracted FK / geometry YAML')
    p.add_argument('--bracket-stl', type=Path)
    p.add_argument('--bracket-unit', choices=['m', 'mm'], help='native bracket STL units')
    p.add_argument('--offset', type=Path, help='assembly or direct offset YAML')
    p.add_argument('--write-offset', type=Path, help='write resolved T_tcp_rb YAML')
    args = p.parse_args()
    if args.urdf.resolve() == DEFAULT_URDF:
        args.assembly = args.assembly or ASSEMBLY
        args.offset = args.offset or OFFSET
    if args.bracket_stl and not args.bracket_unit:
        p.error('Specify --bracket-unit m or mm')
    if args.write_offset and not args.offset:
        p.error('--write-offset requires --offset')
    if args.offset and args.write_offset and args.offset.resolve() == args.write_offset.resolve():
        p.error('Use separate assembly input and resolved output paths')
    inputs = [args.urdf, args.offset, args.bracket_stl, args.assembly, *(args.compare or [])]
    outputs = [path.resolve() for path in (args.write_config, args.write_offset) if path]
    if len(set(outputs)) != len(outputs):
        p.error('--write-config and --write-offset require different output paths')
    if set(outputs) & {path.resolve() for path in inputs if path}:
        p.error('输出文件不能覆盖输入模型、装配偏移或 STL；请另选输出路径')

    try:
        mesh_dir = find_mesh_dir(args.urdf, args.mesh_dir)
        model = ArmModel(args.urdf, tcp_link=args.tcp_link)
        ref = build_reference(model, mesh_dir)
        for j in ref['joints']:
            print(f"{j['name']:28s} {j['parent']} -> {j['child']}: {j['type']} "
                  f"xyz(m)={j['xyz']} rpy(rad)={j['rpy']} axis={j.get('axis')} limits={j.get('limits')}")
        if mesh_dir is None:
            print('未找到配套 meshes/ 目录，跳过 STL 尺寸测量。可用 --mesh-dir 指定网格目录。')
        elif ref['visual_meshes']:
            print('Visual STL local coordinates in millimetres')
            for link, geom in ref['visual_meshes'].items():
                values = [f'{k}={np.round(np.array(geom[k]) * 1000, 3)}' for k in ('min', 'max', 'size')]
                print(link, *values)
        print(f'T_torso_{model.tip_link}(q=0)\n', model.fk(np.zeros(7)))
        if args.bracket_stl:
            scale = {'m': 1.0, 'mm': 1e-3}[args.bracket_unit]
            print('Bracket STL in metres\n', yaml.safe_dump(stl_stats(args.bracket_stl, scale)))
        if args.compare:
            compare_models(model, args.compare)
        if args.assembly:
            show_assembly(args.assembly)
        if args.offset:
            link, mat, report = resolve_offset(yaml.safe_load(args.offset.read_text(encoding='utf-8-sig')), model)
            result = dict(tcp_link=link, T_tcp_rb=pose_fields(mat))
            if report:
                result['marker_fit'] = report
            output = yaml.safe_dump(result, sort_keys=False)
            print(output)
            if args.write_offset:
                args.write_offset.parent.mkdir(parents=True, exist_ok=True)
                args.write_offset.write_text(output, encoding='utf-8')
        if args.write_config:
            write_reference(ref, args.write_config, mesh_dir)
    except (ValueError, OSError, yaml.YAMLError, ET.ParseError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
