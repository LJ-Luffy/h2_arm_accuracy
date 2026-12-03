#!/usr/bin/env python3
"""Build full-body URDFs and fixed-torso MuJoCo models from verified text sources.

Default output is offline/mesh-free. --meshes adds cached official visual meshes
where available, retaining collision proxies and all explicit inertias.
"""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from h2_accuracy.urdf_dynamics import URDFTree, origin, inertial, numbers
from h2_accuracy.kinematics import urdf_chain

H2 = ROOT / 'assets/h2_official/H2.urdf'
WUJI = ROOT / 'assets/wuji_hand2/source/right.urdf'
DEFAULT_CONFIG = ROOT / 'config/wuji_hand2_mount.yaml'
BOUNDS = ROOT / 'assets/wuji_hand2/mesh_bounds.json'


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
    c = yaml.safe_load(Path(path).read_text())
    if c['parent_link'] != 'right_wrist_yaw_link' or c['child_link'] != 'r_mount':
        raise ValueError('Expected right_wrist_yaw_link -> r_mount')
    for k in ('flange_offset_m', 'adapter_axis_parent', 'rpy_rad', 'adapter_com_parent_m'):
        numbers(fmt(c[k]))
    if not np.isclose(np.linalg.norm(c['adapter_axis_parent']), 1, atol=1e-12):
        raise ValueError('adapter_axis_parent must be unit length')
    for k in ('adapter_thickness_m', 'adapter_mass_kg'):
        if not np.isfinite(c[k]) or c[k] < 0:
            raise ValueError(f'{k} must be finite and nonnegative')
    return c


def mount_pose(c):
    T = np.eye(4)
    T[:3, 3] = np.array(c['flange_offset_m']) + c['adapter_thickness_m']*np.array(c['adapter_axis_parent'])
    T[:3, :3] = Rotation.from_euler('xyz', c['rpy_rad']).as_matrix()
    return T


def integrated(c, rigid=False):
    root, hand = ET.parse(H2).getroot(), ET.parse(WUJI).getroot()
    root.set('name', 'H2_wuji_hand2_' + ('rigid' if rigid else 'full'))
    for tag, name in [('link','right_hand_link'), ('joint','right_hand_joint')]:
        root.remove(root.find(f"{tag}[@name='{name}']"))
    T = mount_pose(c)
    fixed(root, 'h2_wuji_mount_joint', c['parent_link'], 'r_mount', T[:3,3], c['rpy_rad'])
    root.remove(root.find("link[@name='r_mount']"))
    if rigid:
        mass, com, I = URDFTree(hand).aggregate('r_mount')
        for link in hand.findall('link'):
            for e in link.findall('inertial'):
                link.remove(e)
        add_inertial(hand.find("link[@name='r_mount']"), mass, com, I)
        for j in hand.findall('joint'):
            j.set('type', 'fixed')
            for tag in ('limit', 'axis', 'dynamics'):
                for e in j.findall(tag):
                    j.remove(e)
    for e in hand:
        root.append(copy.deepcopy(e))
    fixed(root, 'wuji_mount_alias', 'r_mount', 'wuji_right_mount')
    tcp = c['palm_tcp']
    fixed(root, 'wuji_palm_tcp_joint', tcp['parent'], 'wuji_right_palm', tcp['xyz_m'], tcp['rpy_rad'])
    # Extra adapter expressed at the parent wrist datum, not counted twice in Wuji mass.
    adapter = fixed(root, 'h2_wuji_adapter_fixed', 'r_mount', 'h2_wuji_adapter')
    if c['adapter_mass_kg']:
        a,b,d,e,f,g = numbers(fmt(c['adapter_inertia_com_kg_m2']), 6)
        I = np.array([[a,e,f],[e,b,g],[f,g,d]])
        R = T[:3,:3]
        add_inertial(adapter, c['adapter_mass_kg'], R.T @ (np.array(c['adapter_com_parent_m'])-T[:3,3]), R.T @ I @ R)
    add_bracket(root)
    return root


def bracket_data():
    return json.loads((ROOT/'assets/bracket_cad/assembly.json').read_text())


def add_bracket(root):
    # CAD-to-wrist transforms are baked into meshes and mass properties.
    # Attachment link axes coincide with the wrist; native datums remain in assembly.json.
    data=bracket_data()
    for name,part in data['parts'].items():
        link=fixed(root, name+'_joint', 'right_wrist_yaw_link', name)
        add_inertial(link, part['mass_kg'], part['com_m'], np.array(part['inertia_com_kg_m2']))
        vis=ET.SubElement(link,'visual')
        ET.SubElement(ET.SubElement(vis,'geometry'),'mesh',filename=str(ROOT/part['mesh_path']))
    radius=data['assumptions']['marker_diameter_mm']*.0005
    for name,marker in data['markers'].items():
        link=fixed(root,name+'_joint','right_wrist_yaw_link','marker_'+name,marker['center_wrist_m'])
        mass=marker['mass_kg'];add_inertial(link,mass,[0,0,0],np.eye(3)*mass*radius**2*.4)
        for tag in ('visual','collision'):
            e=ET.SubElement(link,tag)
            ET.SubElement(ET.SubElement(e,'geometry'),'sphere',radius=fmt([radius]))
            if tag=='visual':
                ET.SubElement(ET.SubElement(e,'material',name='reflective_'+name),'color',rgba='0.85 1 0.1 1')
    return root


def primitive_geometry(root, bounds, output, meshes=False):
    """Explicit masses remain untouched; AABBs are only contact/visual proxies."""
    compiler = root.find('mujoco/compiler')
    if compiler is not None:
        # The original H2 meshdir would rebase the new relative asset paths twice.
        compiler.set('meshdir', '')
        compiler.set('strippath', 'false')
    for link in root.findall('link'):
        name = link.get('name')
        old = link.find('visual')
        if old is None or name.startswith('marker_M'):
            continue
        mesh = old.find('geometry/mesh')
        original = copy.deepcopy(old)
        for tag in ('visual','collision'):
            for e in link.findall(tag):
                link.remove(e)
        bound = bounds.get(name)
        if bound:
            lo, hi = np.array(bound['min']), np.array(bound['max'])
            center, size = (lo+hi)/2, hi-lo
        else:
            # Non-arm H2 limbs keep exact inertias; fallback geometry is not a CAD proxy.
            center, size = inertial(link)[1], np.full(3, .04)
        visual_mesh = None
        if meshes and mesh is not None:
            base = ROOT / ('assets/wuji_hand2/vendor/meshes/right' if name.startswith('r_') else 'assets/h2_official/meshes')
            candidate = Path(mesh.get('filename')) if name in ('wrist_clamp','marker_holder') else base / Path(mesh.get('filename')).name
            if candidate.exists():
                original.find('geometry/mesh').set('filename', os.path.relpath(candidate, output.parent))
                visual_mesh = original
        for tag in ('visual', 'collision'):
            if tag == 'visual' and visual_mesh is not None:
                link.append(visual_mesh)
                continue
            e = ET.SubElement(link, tag)
            ET.SubElement(e, 'origin', xyz=fmt(center), rpy='0 0 0')
            ET.SubElement(ET.SubElement(e, 'geometry'), 'box', size=fmt(size))
            if tag == 'visual':
                ET.SubElement(ET.SubElement(e, 'material', name='proxy_'+name), 'color', rgba='0.45 0.55 0.65 1')
    return root


def mujoco_model(root, bounds, output, meshes=False):
    tree = URDFTree(root)
    model = ET.Element('mujoco', model=root.get('name'))
    ET.SubElement(model, 'compiler', angle='radian', inertiafromgeom='false', fusestatic='false')
    ET.SubElement(model, 'option', timestep='0.001', gravity='0 0 -9.81', integrator='implicitfast',
                  solver='Newton', iterations='100', tolerance='1e-12')
    defaults = ET.SubElement(model, 'default')
    ET.SubElement(defaults, 'joint', damping='0', armature='0', frictionloss='0')
    # contype 1 / conaffinity 2: collide with environment (type 2), not self.
    ET.SubElement(defaults, 'geom', contype='1', conaffinity='2', friction='0.8 0.005 0.0001',
                  density='0', rgba='0.4 0.5 0.6 1')
    asset, world, act = [ET.SubElement(model, tag) for tag in ('asset','worldbody','actuator')]
    if meshes:
        ET.SubElement(asset,'texture',name='sky',type='skybox',builtin='gradient',rgb1='0.20 0.27 0.36',rgb2='0.65 0.73 0.81',width='512',height='1024')
    ET.SubElement(model,'visual')
    ET.SubElement(model.find('visual'),'global',offwidth='1920',offheight='1080')
    ET.SubElement(world, 'light', pos='1 -2 2', dir='-0.3 0.4 -1', diffuse='0.8 0.8 0.8')
    ET.SubElement(world, 'light', pos='-1 1 1', dir='0 -0.2 -1', diffuse='0.5 0.5 0.5')
    arm_chain = urdf_chain(H2, tip='right_wrist_yaw_link')
    first = arm_chain[0]['name']
    def visit(parent, name, joint=None, reference=False):
        T = np.eye(4) if joint is None else origin(joint.find('origin'))
        body = ET.SubElement(parent, 'body', name=name, pos=fmt(T[:3,3]), quat=quat(T[:3,:3]))
        m,c,I = tree.inertias[name]
        if m:
            ET.SubElement(body, 'inertial', mass=fmt([m]), pos=fmt(c),
                          fullinertia=fmt([I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]]))
        if joint is not None and joint.get('type') != 'fixed' and not reference:
            n = joint.get('name'); lim = joint.find('limit'); effort = float(lim.get('effort'))
            ET.SubElement(body, 'joint', name=n, type='hinge', axis=joint.find('axis').get('xyz'),
                          limited='true', range=f"{lim.get('lower')} {lim.get('upper')}",
                          actuatorfrclimited='true', actuatorfrcrange=fmt([-effort, effort]))
            ET.SubElement(act, 'motor', name=n+'_motor', joint=n, gear='1',
                          ctrllimited='true', ctrlrange=fmt([-effort, effort]),
                          forcelimited='true', forcerange=fmt([-effort, effort]))
        if name in bounds:
            bound = bounds[name]; lo, hi = np.array(bound['min']), np.array(bound['max'])
            color = '0.85 0.52 0.17 1' if 'thumb' in name else ('0.12 0.18 0.24 1' if name in ('r_mount','r_wrist') else '0.65 0.72 0.78 1')
            if name=='wrist_clamp': color='0.1 0.35 0.55 1'
            if name=='marker_holder': color='0.9 0.35 0.1 1'
            ET.SubElement(body, 'geom', name=name+'_collision', type='box', pos=fmt((lo+hi)/2),
                          size=fmt((hi-lo)/2), group='3' if meshes else '0', rgba=color)
            if meshes:
                base = ROOT / ('assets/wuji_hand2/vendor/meshes/right' if name.startswith('r_') else 'assets/h2_official/meshes')
                path = ROOT/bracket_data()['parts'][name]['mesh_path'] if name in ('wrist_clamp','marker_holder') else base / (name + ('.STL' if name.startswith('r_') else '.stl'))
                if not path.exists():
                    raise FileNotFoundError(f'{path}: run scripts/fetch_wuji_hand2.py --extras')
                ET.SubElement(asset, 'mesh', name=name, file=os.path.relpath(path, output.parent))
                ET.SubElement(body, 'geom', type='mesh', mesh=name, contype='0', conaffinity='0', group='1', rgba=color)
        if name.startswith('marker_M'):
            marker=bracket_data()['markers'][name.removeprefix('marker_')]
            ET.SubElement(body,'geom',name=name+'_sphere',type='sphere',size=fmt([marker['diameter_mm']*.0005]),rgba='0.85 1 0.12 1',group='1' if meshes else '0')
            ET.SubElement(body,'site',name=name+'_center',size='.001',rgba='1 1 1 1')
        if name in ('right_wrist_yaw_link','r_mount','r_wrist','wuji_right_palm','wuji_right_mount'):
            ET.SubElement(body, 'site', name=name+'_frame', size='0.002', rgba='0.1 0.8 0.8 1')
        for j in tree.children[name]:
            child=j.find('child').get('link')
            if name == 'torso_link' and j.get('name') != first:
                if not meshes or not child.startswith(('head_','left_')): continue
                visit(body,child,j,reference=True)
            else:
                visit(body,child,j,reference=reference)
    visit(world, 'torso_link')
    return model


def summary(c, bounds):
    t = URDFTree(WUJI)
    mass, com, I = t.aggregate('r_mount')
    # Exact assembled mesh AABB is stored separately by the rendering script.
    records = {}
    for n,(m,p,J) in t.inertias.items():
        records[n] = dict(mass_kg=m, com_link_m=p.tolist(), inertia_com_link_kg_m2=J.tolist())
    payload_root=integrated(c,rigid=True)
    wrist=payload_root.find("link[@name='right_wrist_yaw_link']")
    wrist.remove(wrist.find('inertial'))
    payload_mass,payload_com,payload_I=URDFTree(payload_root).aggregate('right_wrist_yaw_link')
    return dict(source_version='2026.11.26', hand_mass_kg=mass, hand_com_mount_m=com.tolist(),
                hand_inertia_com_mount_kg_m2=I.tolist(), hand_pose='all 20 joint angles zero',
                link_count=len(t.links), actuated_hand_joints=[j.get('name') for j in t.root.findall('joint') if j.get('type')=='revolute'],
                T_wrist_mount=mount_pose(c).tolist(), per_link=records, bracket_parts={name:{key:p[key] for key in ('mass_kg','com_m','inertia_com_kg_m2','volume_mm3','mass_source')} for name,p in bracket_data()['parts'].items()},
                wrist_payload_mass_kg=payload_mass, wrist_payload_com_m=payload_com.tolist(),
                wrist_payload_inertia_com_kg_m2=payload_I.tolist(),
                model_caveats=['Official tactile pad masses are provisional.',
                              'Direct hand mount uses official STL forward envelope; recess depth unmeasured.',
                              'STEP bracket nominal density 1.24 g/cm3; sphere hardware dimensions unmeasured.',
                              'Zero hand posture is splayed, not all fingers parallel.',
                              'Collision boxes are proxies; self collision disabled in reference MJCF.'])


def refresh_bounds():
    """Recompute local proxy bounds from checksum-locked meshes, never from inertia."""
    from h2_accuracy.stl_utils import stl_stats
    hand_lock = json.loads((ROOT/'assets/wuji_hand2/source_manifest.json').read_text())
    entries = [(ROOT/'assets/wuji_hand2/vendor'/item['path'], item['sha256'])
               for item in hand_lock['files'] if item['path'].lower().endswith('.stl')]
    external = json.loads((ROOT/'assets/wuji_hand2/external_assets.json').read_text())
    entries += [(ROOT/item['path'], item['sha256']) for item in external
                if item['path'].lower().endswith('.stl')]
    bounds = {}
    for path, expected in entries:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Mesh checksum mismatch: {path}; fetch verified assets first')
        stats = stl_stats(path)
        bounds[path.stem] = dict(min=stats['min'], max=stats['max'])
    BOUNDS.write_text(json.dumps(bounds, indent=2, sort_keys=True)+'\n')


def build(config=DEFAULT_CONFIG, output_root=ROOT, meshes=False):
    output_root = Path(output_root)
    c = load_config(config); bounds = json.loads(BOUNDS.read_text())
    for name,part in bracket_data()['parts'].items():
        bounds[name]=dict(zip(('min','max'),part['bounds_wrist_m']))
    lock = json.loads((ROOT/'assets/wuji_hand2/source_manifest.json').read_text())
    expected = next(x['sha256'] for x in lock['files'] if x['path']=='urdf/right.urdf')
    if hashlib.sha256(WUJI.read_bytes()).hexdigest() != expected:
        raise ValueError('Official Wuji URDF snapshot checksum mismatch')
    for rigid in (False, True):
        root = integrated(c, rigid)
        urdf_name = 'H2_wuji_hand2' + ('_rigid' if rigid else '') + '.urdf'
        xml_name = 'h2_right_arm_wuji2' + ('' if rigid else '_full') + '.xml'
        suffix = 'generated' if meshes else ''
        u = output_root/'assets/h2_wuji2'/suffix/urdf_name
        x = output_root/'sim'/suffix/xml_name
        write_xml(mujoco_model(root, bounds, x, meshes), x)
        write_xml(primitive_geometry(copy.deepcopy(root), bounds, u, meshes), u)
    target = output_root/'assets/h2_wuji2/inertial_summary.json'
    if not meshes:
        target.write_text(json.dumps(summary(c,bounds), indent=2)+'\n')
    print(f'Built full and rigid URDF / MJCF under {output_root}; meshes={meshes}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--output-root', type=Path, default=ROOT)
    p.add_argument('--meshes', action='store_true')
    p.add_argument('--refresh-bounds', action='store_true', help='regenerate proxy AABBs from all verified cached meshes')
    a=p.parse_args()
    if a.refresh_bounds:
        refresh_bounds()
    build(a.config,a.output_root,a.meshes)


if __name__ == '__main__':
    main()
