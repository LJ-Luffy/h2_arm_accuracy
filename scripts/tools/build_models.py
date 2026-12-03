#!/usr/bin/env python3
"""生成合成 URDF、离线物理场景和使用官方网格的 MuJoCo 场景。"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from h2_accuracy.urdf_dynamics import URDFTree, origin, inertial, numbers
from h2_accuracy.kinematics import BASE, WRIST, urdf_chain

H2 = ROOT / 'models/h2/H2.urdf'
WUJI = ROOT / 'models/wuji_hand2/source/right.urdf'
DEFAULT_CONFIG = ROOT / 'config/mount_and_markers.yaml'
ASSEMBLED = ROOT / 'models/assembled'
BRACKET = ROOT / 'models/bracket'
BOUNDS = ASSEMBLED / 'mesh_bounds.json'


def fmt(a):
    return ' '.join(format(float(x), '.17g') for x in np.asarray(a).ravel())


def quat(R):
    q = Rotation.from_matrix(R).as_quat()
    return fmt(q[[3, 0, 1, 2]])


def write_xml(root, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
    with path.open('a') as f:
        f.write('\n')


def add_inertial(link, m, c, I):
    e = ET.SubElement(link, 'inertial')
    ET.SubElement(e, 'origin', xyz=fmt(c), rpy='0 0 0')
    ET.SubElement(e, 'mass', value=fmt([m]))
    ET.SubElement(e, 'inertia', **dict(zip(('ixx','iyy','izz','ixy','ixz','iyz'),
                     [fmt([v]) for v in [I[0,0], I[1,1], I[2,2], I[0,1], I[0,2], I[1,2]]])))


def fixed(root, name, parent, child, xyz=(0,0,0), rpy=(0,0,0)):
    ET.SubElement(root, 'link', name=child)
    j = ET.SubElement(root, 'joint', name=name, type='fixed')
    ET.SubElement(j, 'parent', link=parent)
    ET.SubElement(j, 'child', link=child)
    ET.SubElement(j, 'origin', xyz=fmt(xyz), rpy=fmt(rpy))
    return root.find(f"link[@name='{child}']")


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if (config['base_link'], config['tcp_link']) != (BASE, WRIST):
        raise ValueError(f'安装配置须使用 {BASE} 和 {WRIST}')
    hand_pose = config['hand_mount']
    numbers(fmt(hand_pose['xyz_m']), 3)
    numbers(fmt(hand_pose['rpy_rad']), 3)
    return config


def mount_pose(config):
    hand_pose = config['hand_mount']
    T = np.eye(4)
    T[:3, 3] = hand_pose['xyz_m']
    T[:3, :3] = Rotation.from_euler('xyz', hand_pose['rpy_rad']).as_matrix()
    return T


def direct_hand():
    hand = ET.parse(WUJI).getroot()
    # The photo shows the hand neck in the H2 end opening. Remove the OEM
    # mount as a complete assembly, including its 69 g inertial entry.
    hand.remove(hand.find("joint[@name='r_wrist_fixed']"))
    hand.remove(hand.find("link[@name='r_mount']"))
    return hand


def integrated(config, rigid=False, assembly=None):
    root, hand = ET.parse(H2).getroot(), direct_hand()
    root.set('name', 'H2_wuji_hand2_' + ('rigid' if rigid else 'full'))
    for tag, name in [('link','right_hand_link'), ('joint','right_hand_joint')]:
        root.remove(root.find(f"{tag}[@name='{name}']"))
    pose = config['hand_mount']
    fixed(root, 'h2_wuji_direct_joint', WRIST, 'r_wrist', pose['xyz_m'], pose['rpy_rad'])
    root.remove(root.find("link[@name='r_wrist']"))
    if rigid:
        mass, com, inertia = URDFTree(hand).aggregate('r_wrist')
        for link in hand.findall('link'):
            for element in link.findall('inertial'):
                link.remove(element)
        add_inertial(hand.find("link[@name='r_wrist']"), mass, com, inertia)
        for joint in hand.findall('joint'):
            joint.set('type', 'fixed')
            for element in list(joint):
                if element.tag in ('limit', 'axis', 'dynamics'):
                    joint.remove(element)
    root.extend(hand)
    add_bracket(root, bracket_data() if assembly is None else assembly)
    return root


def bracket_data():
    return json.loads((BRACKET / 'assembly.json').read_text())


def add_bracket(root, data):
    # CAD-to-wrist transforms are baked into meshes and mass properties.
    # Attachment link axes coincide with the wrist; native datums remain in assembly.json.
    for name,part in data['parts'].items():
        link=fixed(root, name+'_joint', 'right_wrist_yaw_link', name)
        add_inertial(link, part['mass_kg'], part['com_m'], np.array(part['inertia_com_kg_m2']))
        vis=ET.SubElement(link,'visual')
        ET.SubElement(ET.SubElement(vis,'geometry'),'mesh',filename=part['mesh_file'])
    radius=data['marker_diameter_mm']*.0005
    for name,marker in data['markers'].items():
        link=fixed(root,name+'_joint','right_wrist_yaw_link','marker_'+name,marker['center_wrist_m'])
        mass=marker['mass_kg'];add_inertial(link,mass,[0,0,0],np.eye(3)*mass*radius**2*.4)
        for tag in ('visual','collision'):
            e=ET.SubElement(link,tag)
            ET.SubElement(ET.SubElement(e,'geometry'),'sphere',radius=fmt([radius]))
            if tag=='visual':
                ET.SubElement(ET.SubElement(e,'material',name='reflective_'+name),'color',rgba='0.93 0.98 0.71 1')
    return root


def mesh_path(name, filename):
    if name in ('wrist_clamp', 'marker_holder'):
        folder = BRACKET
    elif name.startswith('r_'):
        folder = ROOT / 'models/wuji_hand2/vendor/meshes/right'
    else:
        folder = ROOT / 'models/h2/meshes'
    return os.path.relpath(folder / Path(filename).name, ASSEMBLED)


def box_bound(link, bounds):
    bound = bounds.get(link.get('name'))
    if bound is None:
        return inertial(link)[1], np.full(3, .02)
    lo, hi = np.array(bound['min']), np.array(bound['max'])
    return (lo + hi) / 2, (hi - lo) / 2


def urdf_geometry(root, bounds):
    """Keep actual visual meshes; use mesh-derived boxes for collision queries."""
    compiler = root.find('mujoco/compiler')
    if compiler is not None:
        compiler.set('meshdir', '')
        compiler.set('strippath', 'false')
    for link in root.findall('link'):
        name = link.get('name')
        visual = link.find('visual')
        if visual is None or name.startswith('marker_M'):
            continue
        mesh = visual.find('geometry/mesh')
        if mesh is not None:
            mesh.set('filename', mesh_path(name, mesh.get('filename')))
        for element in link.findall('collision'):
            link.remove(element)
        center, half = box_bound(link, bounds)
        collision = ET.SubElement(link, 'collision')
        ET.SubElement(collision, 'origin', xyz=fmt(center), rpy='0 0 0')
        ET.SubElement(ET.SubElement(collision, 'geometry'), 'box', size=fmt(2 * half))
    return root


def visual_style(link):
    name = link.get('name')
    if name == 'wrist_clamp':
        return '0.19 0.28 0.34 1'
    if name == 'marker_holder':
        return '0.88 0.44 0.13 1'
    if name.startswith('r_'):
        material = link.find('visual/material/color')
        if material is not None and material.get('rgba') == '0 0 0 1':
            return '0.12 0.14 0.17 1'
        if material is not None:
            return material.get('rgba')
    return '0.69 0.74 0.79 1'


def seal_mesh(asset):
    """A thin green annulus at the joint for the visual scene, with no dynamics."""
    count = 32
    angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
    section = [(-.00035, .0127), (.00035, .0127), (.00035, .014), (-.00035, .014)]
    vertices = [(x, r * np.cos(a), r * np.sin(a)) for x, r in section for a in angle]
    faces = []
    for side in range(len(section)):
        for index in range(count):
            a = side * count + index
            b = side * count + (index + 1) % count
            c = (side + 1) % len(section) * count + (index + 1) % count
            d = (side + 1) % len(section) * count + index
            faces.extend([(a, c, b), (a, d, c)])
    ET.SubElement(asset, 'mesh', name='wrist_seal', vertex=fmt(vertices),
                  face=' '.join(str(i) for face in faces for i in face))


def mujoco_model(root, bounds, assembly, config, visual=False):
    tree = URDFTree(root)
    model = ET.Element('mujoco', model=root.get('name'))
    ET.SubElement(model, 'compiler', angle='radian', inertiafromgeom='false', fusestatic='false')
    ET.SubElement(model, 'option', timestep='0.001', gravity='0 0 -9.81', integrator='implicitfast',
                  solver='Newton', iterations='100', tolerance='1e-12')
    defaults = ET.SubElement(model, 'default')
    ET.SubElement(defaults, 'joint', damping='0', armature='0', frictionloss='0')
    # Type 1 can contact external fixtures (type 2). Arm clearance is checked by the planner.
    ET.SubElement(defaults, 'geom', contype='1', conaffinity='2', friction='0.8 0.005 0.0001',
                  density='0', rgba='0.4 0.5 0.6 1')
    asset, world, actuators = (ET.SubElement(model, tag) for tag in ('asset', 'worldbody', 'actuator'))
    if visual:
        ET.SubElement(asset, 'texture', name='sky', type='skybox', builtin='gradient',
                      rgb1='0.18 0.24 0.31', rgb2='0.58 0.66 0.74', width='512', height='1024')
        ET.SubElement(asset, 'material', name='reflective_ball', rgba='0.95 0.98 0.72 1',
                      specular='0.85', shininess='0.8', emission='0.35')
        seal_mesh(asset)
    ET.SubElement(ET.SubElement(model, 'visual'), 'global', offwidth='1920', offheight='1080')
    ET.SubElement(world, 'light', pos='1 -2 2', dir='-0.3 0.4 -1', diffuse='0.8 0.8 0.8')
    ET.SubElement(world, 'light', pos='-1 1 1', dir='0 -0.2 -1', diffuse='0.5 0.5 0.5')
    first = urdf_chain(H2, tip=WRIST)[0]['name']

    def visit(parent, name, joint=None, reference=False):
        T = np.eye(4) if joint is None else origin(joint.find('origin'))
        body = ET.SubElement(parent, 'body', name=name, pos=fmt(T[:3, 3]), quat=quat(T[:3, :3]))
        mass, center, inertia = tree.inertias[name]
        if mass:
            ixx, iyy, izz = np.diag(inertia)
            ET.SubElement(body, 'inertial', mass=fmt([mass]), pos=fmt(center),
                          fullinertia=fmt([ixx, iyy, izz, inertia[0, 1], inertia[0, 2], inertia[1, 2]]))
        if joint is not None and joint.get('type') != 'fixed' and not reference:
            joint_name = joint.get('name')
            limits = joint.find('limit')
            effort = float(limits.get('effort'))
            torque_range = fmt([-effort, effort])
            ET.SubElement(body, 'joint', name=joint_name, type='hinge', axis=joint.find('axis').get('xyz'),
                          limited='true', range=f"{limits.get('lower')} {limits.get('upper')}",
                          actuatorfrclimited='true', actuatorfrcrange=torque_range)
            ET.SubElement(actuators, 'motor', name=joint_name+'_motor', joint=joint_name, gear='1',
                          ctrllimited='true', ctrlrange=torque_range,
                          forcelimited='true', forcerange=torque_range)
        link = tree.links[name]
        if name.startswith('marker_M'):
            marker = assembly['markers'][name.removeprefix('marker_')]
            material = {'material': 'reflective_ball'} if visual else {}
            ET.SubElement(body, 'geom', name=name+'_sphere', type='sphere',
                          size=fmt([marker['diameter_mm'] / 2000]), rgba='0.95 0.98 0.72 1', **material)
        elif link.find('visual') is not None:
            center, half = box_bound(link, bounds)
            ET.SubElement(body, 'geom', name=name+'_collision', type='box', pos=fmt(center),
                          size=fmt(half), group='3' if visual else '0', rgba=visual_style(link))
            if visual:
                mesh = link.find('visual/geometry/mesh')
                if mesh is not None:
                    V = origin(link.find('visual/origin'))
                    ET.SubElement(asset, 'mesh', name=name, file=mesh_path(name, mesh.get('filename')))
                    ET.SubElement(body, 'geom', type='mesh', mesh=name, pos=fmt(V[:3, 3]), quat=quat(V[:3, :3]),
                                  contype='0', conaffinity='0', group='1', rgba=visual_style(link))
        if name == WRIST:
            ET.SubElement(body, 'site', name='tcp', size='0.0015', rgba='0.1 0.8 0.8 1')
            if visual:
                x, y, z = config['hand_mount']['xyz_m']
                neck_z = bounds['r_wrist']['max'][2]
                ET.SubElement(body, 'geom', name='wrist_seal', type='mesh', mesh='wrist_seal',
                              pos=fmt([x - neck_z, y, z]), group='1', contype='0', conaffinity='0',
                              rgba='0.16 0.51 0.32 1')
        for child_joint in tree.children[name]:
            child = child_joint.find('child').get('link')
            if name == BASE and child_joint.get('name') != first:
                if visual and child.startswith(('head_', 'left_')):
                    visit(body, child, child_joint, reference=True)
            else:
                visit(body, child, child_joint, reference=reference)

    visit(world, BASE)
    return model


def mass_summary(tree, link):
    mass, com, inertia = tree.aggregate(link)
    return dict(mass_kg=mass, com_m=com.tolist(), inertia_com_kg_m2=inertia.tolist())


def summary(config, assembly, rigid):
    combined = copy.deepcopy(rigid)
    wrist = combined.find(f"link[@name='{WRIST}']")
    wrist.remove(wrist.find('inertial'))
    fixture = copy.deepcopy(combined)
    fixture.remove(fixture.find("joint[@name='h2_wuji_direct_joint']"))
    removed = URDFTree(WUJI).inertias['r_mount'][0]
    return dict(
        removed_oem_mount_mass_kg=removed,
        T_wrist_r_wrist=mount_pose(config).tolist(),
        hand_r_wrist=mass_summary(URDFTree(rigid), 'r_wrist'),
        clamp_holder_and_markers_in_wrist=mass_summary(URDFTree(fixture), WRIST),
        wrist_payload=mass_summary(URDFTree(combined), WRIST),
        selected_mount=assembly['selected_mount'],
    )


def refresh_bounds():
    """Recompute local proxy bounds from checksum-locked meshes, never from inertia."""
    from h2_accuracy.stl_utils import stl_stats
    hand_lock = json.loads((ROOT/'models/wuji_hand2/source_manifest.json').read_text())
    entries = [(ROOT/'models/wuji_hand2/vendor'/item['path'], item['sha256'])
               for item in hand_lock['files'] if item['path'].lower().endswith('.stl')]
    external = json.loads((ROOT/'models/h2/mesh_manifest.json').read_text())
    entries += [(ROOT/item['path'], item['sha256']) for item in external
                if item['path'].lower().endswith('.stl')]
    bounds = {}
    for path, expected in entries:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Mesh checksum mismatch: {path}; fetch verified assets first')
        stats = stl_stats(path)
        bounds[path.stem] = dict(min=stats['min'], max=stats['max'])
    BOUNDS.write_text(json.dumps(bounds, indent=2, sort_keys=True)+'\n')


def build(config=DEFAULT_CONFIG, output_root=ROOT):
    config = load_config(config)
    assembly = bracket_data()
    if (config['bracket'] != assembly['bracket_parameters']
            or not np.allclose(mount_pose(config), assembly['T_wrist_r_wrist'], atol=1e-12, rtol=0)):
        raise ValueError('装配参数已变更，请先运行 scripts/tools/parse_bracket_cad.py')
    bounds = json.loads(BOUNDS.read_text())
    for name, part in assembly['parts'].items():
        bounds[name] = dict(zip(('min', 'max'), part['bounds_wrist_m']))
    lock = json.loads((ROOT/'models/wuji_hand2/source_manifest.json').read_text())
    expected = next(item['sha256'] for item in lock['files'] if item['path'] == 'urdf/right.urdf')
    if hashlib.sha256(WUJI.read_bytes()).hexdigest() != expected:
        raise ValueError('官方 Wuji URDF 快照校验失败')

    output = Path(output_root) / 'models/assembled'
    full = integrated(config, assembly=assembly)
    rigid = integrated(config, rigid=True, assembly=assembly)
    write_xml(urdf_geometry(copy.deepcopy(full), bounds), output / 'H2_wuji_hand2.urdf')
    write_xml(urdf_geometry(copy.deepcopy(rigid), bounds), output / 'H2_wuji_hand2_rigid.urdf')
    for name, visual in [('h2_arm_sim.xml', False), ('h2_arm_visual.xml', True)]:
        write_xml(mujoco_model(rigid, bounds, assembly, config, visual), output / name)
    (output / 'inertial_summary.json').write_text(json.dumps(summary(config, assembly, rigid), indent=2)+'\n')
    print(f'模型已生成到 {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output-root', type=Path, default=ROOT)
    parser.add_argument('--refresh-bounds', action='store_true', help='用已校验的官方网格重新计算包围盒')
    args = parser.parse_args()
    if args.refresh_bounds:
        refresh_bounds()
    build(args.config, args.output_root)


if __name__ == '__main__':
    main()
