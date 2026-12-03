"""Offline invariants run on system Python; MuJoCo checks run in the sim venv."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts/tools'))
from h2_accuracy.kinematics import ArmModel,resolve_offset
from h2_accuracy.urdf_dynamics import URDFTree
from build_models import build
FULL=ROOT/'models/assembled/H2_wuji_hand2.urdf'
RIGID=ROOT/'models/assembled/H2_wuji_hand2_rigid.urdf'
SOURCE=ROOT/'models/wuji_hand2/source/right.urdf'
NECK=json.loads((ROOT/'models/assembled/neck_cut.json').read_text())
HAS_MUJOCO=importlib.util.find_spec('mujoco') is not None


class WujiOfflineTests(unittest.TestCase):
    def test_sources_and_h2_baseline_hash(self):
        self.assertEqual(hashlib.sha256((ROOT/'models/h2/H2.urdf').read_bytes()).hexdigest(),
                         'ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571')
        lock=json.loads((ROOT/'models/wuji_hand2/source_manifest.json').read_text())
        for name in ('urdf/right.urdf','mjcf/right.xml'):
            expected=next(v['sha256'] for v in lock['files'] if v['path']==name)
            self.assertEqual(hashlib.sha256((SOURCE.parent/Path(name).name).read_bytes()).hexdigest(),expected)

    def test_all_h2_kinematics_inertias_preserved(self):
        source=ET.parse(ROOT/'models/h2/H2.urdf').getroot();target=ET.parse(FULL).getroot()
        def canonical(e):
            return (e.tag,e.attrib,[canonical(c) for c in e]) if e is not None else None
        for link in source.findall('link'):
            n=link.get('name')
            if n=='right_hand_link':continue
            self.assertEqual(canonical(link.find('inertial')),canonical(target.find(f"link[@name='{n}']/inertial")),n)
        for j in source.findall('joint'):
            if j.get('name')=='right_hand_joint':continue
            self.assertEqual(canonical(j),canonical(target.find(f"joint[@name='{j.get('name')}']")))
        self.assertIsNone(target.find("link[@name='right_hand_link']"))
        self.assertIsNone(target.find("joint[@name='right_hand_joint']"))

    def test_twenty_dof_and_exact_rigid_mass_properties(self):
        source=URDFTree(SOURCE);full=URDFTree(FULL);rigid=URDFTree(RIGID)
        self.assertEqual(len(source.links),33)
        self.assertEqual(sum(j.get('type')=='revolute' for j in source.root.findall('joint')),20)
        self.assertEqual(len(source.poses('r_mount')[0]),33)
        for a,b,c in zip(source.aggregate('r_wrist'),full.aggregate('r_wrist'),rigid.aggregate('r_wrist')):
            np.testing.assert_allclose(a,b,atol=1e-15,rtol=0)
            np.testing.assert_allclose(a,c,atol=1e-15,rtol=0)
        self.assertAlmostEqual(source.aggregate('r_mount')[0],.6878,places=14)
        self.assertAlmostEqual(full.aggregate('r_wrist')[0],.6188,places=14)
        for tree in (full, rigid):
            self.assertNotIn('r_mount', tree.links)
            self.assertEqual(tree.parent['r_wrist'].find('parent').get('link'), 'r_mount_neck')
            self.assertEqual(tree.parent['r_mount_neck'].find('parent').get('link'), 'right_wrist_yaw_link')
            self.assertAlmostEqual(tree.aggregate('r_mount_neck')[0],
                                   .6188 + NECK['neck']['estimated_mass_kg'], places=14)
        self.assertEqual(sum(j.get('type')=='revolute' for j in full.root.findall('joint')),
                         sum(j.get('type')=='revolute' for j in rigid.root.findall('joint'))+20)

    def test_mount_axes_anatomy_and_tcp(self):
        arm = ArmModel(FULL)
        self.assertEqual(arm.tip_link, 'right_wrist_yaw_link')
        q = np.zeros(7)
        T = np.linalg.solve(arm.fk(q), arm.fk(q, 'r_wrist'))
        cut_frame = np.linalg.solve(arm.fk(q), arm.fk(q, 'r_mount_neck'))
        np.testing.assert_allclose(cut_frame[:3, :3], [[0, 0, -1], [0, 1, 0], [1, 0, 0]], atol=1e-15)
        oem_frame = URDFTree(SOURCE).poses('r_mount')[0]['r_wrist']
        np.testing.assert_allclose(T, cut_frame @ oem_frame, atol=1e-15)
        bounds = json.loads((ROOT/'models/assembled/mesh_bounds.json').read_text())
        end_x = bounds['right_wrist_yaw_link']['max'][0]
        f = cut_frame @ np.array([0., 0., NECK['cut_z_mm'] / 1000, 1.])
        self.assertAlmostEqual(f[0], end_x, places=14)
        np.testing.assert_allclose(f[:3], NECK['h2_face_center_wrist_m'], atol=1e-14)
        self.assertGreater(T[0, 3] - bounds['r_wrist']['max'][2] - end_x, .017)
        p = URDFTree(SOURCE).poses('r_wrist')[0]
        thumb = T[:3, :3] @ p['r_thumb_tip'][:3, 3]
        middle = T[:3, :3] @ p['r_middle_finger_tip'][:3, 3]
        self.assertGreater(thumb[2], middle[2] + .09)
        self.assertGreater(middle[0], .16)
        self.assertNotIn('r_mount', arm.tcp_links)
        self.assertIn('r_mount_neck', arm.tcp_links)
        with self.assertRaises(ValueError):
            resolve_offset({'tcp_link': 'r_wrist', 'T_tcp_rb': {'xyz_m': [0, 0, 0], 'quat_xyzw': [0, 0, 0, 1]}}, arm)
        with self.assertRaises(ValueError):
            arm.fk(q, 'r_thumb_tip')

    def test_wrist_fk_remains_baseline(self):
        a,b=ArmModel(),ArmModel(FULL)
        for q in np.random.default_rng(37).uniform(-.4,.4,(10,7)):
            np.testing.assert_allclose(a.fk(q,'right_wrist_yaw_link'),b.fk(q,'right_wrist_yaw_link'),atol=1e-15)

    def test_gravity_matches_potential_energy_gradient(self):
        a=ArmModel(FULL);tree=URDFTree(FULL);q=np.array([-.3,-.2,.1,.7,.2,-.1,.3]);g=np.array([1.,2.,-9.4])
        def energy(q):
            poses=tree.poses('torso_link',dict(zip(a.joint_names,q)))[0]
            return -sum(m*g@(T[:3,:3]@c+T[:3,3]) for n,T in poses.items() for m,c,I in [tree.inertias[n]])
        numeric=[]
        for j in range(7):
            delta=np.zeros(7);delta[j]=1e-5
            numeric.append((energy(q+delta)-energy(q-delta))/(2e-5))
        np.testing.assert_allclose(a.gravity_torque(q,g),numeric,atol=2e-8,rtol=0)

    def test_combined_wrist_payload_inertia(self):
        path = ROOT/'models/assembled/inertial_summary.json'
        summary = json.loads(path.read_text())
        tree = URDFTree(RIGID)
        original_mass, original_com, original_inertia = tree.inertias['right_wrist_yaw_link']
        mass, com, inertia = tree.aggregate('right_wrist_yaw_link')
        payload = summary['wrist_payload']
        self.assertAlmostEqual(original_mass + payload['mass_kg'], mass, places=14)
        np.testing.assert_allclose(original_mass * original_com + payload['mass_kg'] * np.array(payload['com_m']),
                                   mass * com, atol=1e-16)
        def shifted(body_mass, body_com, tensor):
            delta = body_com - com
            return tensor + body_mass * (delta @ delta * np.eye(3) - np.outer(delta, delta))
        expected = shifted(original_mass, original_com, original_inertia)
        expected += shifted(payload['mass_kg'], np.array(payload['com_m']), np.array(payload['inertia_com_kg_m2']))
        np.testing.assert_allclose(expected, inertia, atol=1e-17)

    def test_rebuild_offline_is_equivalent(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(output_root=tmp)
            for name in ('H2_wuji_hand2.urdf', 'H2_wuji_hand2_rigid.urdf', 'h2_arm_sim.xml', 'h2_arm_visual.xml'):
                rel = Path('models/assembled')/name
                output = (Path(tmp)/rel).read_bytes()
                self.assertNotIn(b'r_mount.STL', output)
                if name == 'h2_arm_sim.xml':
                    self.assertNotIn(b'<mesh ', output)
                actual = list(ET.fromstring(output).iter())
                expected = list(ET.parse(ROOT/rel).getroot().iter())
                self.assertEqual(len(actual), len(expected))
                for a, b in zip(actual, expected):
                    self.assertEqual(a.tag, b.tag)
                    self.assertEqual(a.attrib.keys(), b.attrib.keys())
                    for key, value in a.attrib.items():
                        reference = b.get(key)
                        if value == reference:
                            continue
                        try:
                            numbers = [float(v) for v in value.split()]
                            baseline = [float(v) for v in reference.split()]
                        except ValueError:
                            self.assertEqual(value, reference)
                        else:
                            np.testing.assert_allclose(numbers, baseline, atol=1e-14, rtol=1e-14)
            rel = Path('models/assembled/inertial_summary.json')
            actual = json.loads((Path(tmp)/rel).read_text())
            expected = json.loads((ROOT/rel).read_text())
            for name in ('hand_r_wrist', 'clamp_holder_and_markers_in_wrist', 'wrist_payload'):
                for key in ('mass_kg', 'com_m', 'inertia_com_kg_m2'):
                    np.testing.assert_allclose(actual[name][key], expected[name][key], atol=1e-14, rtol=1e-14)

    def test_bad_gravity_and_joint_inputs(self):
        arm=ArmModel(FULL)
        for q in ([0]*6,[0]*6+[float('nan')]):
            with self.assertRaises(ValueError):arm.gravity_torque(q)
        with self.assertRaises(ValueError):arm.gravity_torque(np.zeros(7),[0,0,float('inf')])
        with self.assertRaises(ValueError):arm.gravity_torque(np.zeros(7),finger_q={'right_elbow_joint':1})
        with self.assertRaises(ValueError):ArmModel(ROOT/'models/h2/kinematics.yaml').gravity_torque(np.zeros(7))


@unittest.skipUnless(HAS_MUJOCO,'MuJoCo optional: use .venv/bin/python for physics tests')
class WujiPhysicsTests(unittest.TestCase):
    def test_random_fk_gravity_com_and_inertia(self):
        import mujoco
        from build_models import DEFAULT_CONFIG, bracket_data, integrated, load_config, model_bounds, mujoco_model
        from h2_accuracy.kinematics import WRIST
        from h2_control.model import ArmKinematics
        from h2_sim.runtime import ArmSimulation

        rigid = ArmSimulation()
        arm = ArmKinematics()
        assembly = bracket_data()
        mount = load_config(DEFAULT_CONFIG)
        source = integrated(mount, assembly=assembly)
        full_arm = ArmModel(FULL)
        xml = mujoco_model(source, model_bounds(assembly), assembly, mount)
        full = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        data = mujoco.MjData(full)
        inertia = np.empty((full.nv, full.nv))

        rng = np.random.default_rng(20261203)
        for sample in range(20):
            with self.subTest(sample=sample):
                q = rng.uniform(arm.lower + .1, arm.upper - .1)
                gravity = Rotation.from_rotvec(rng.uniform(-.4, .4, 3)).apply([0, 0, -9.81])
                rigid.model.opt.gravity[:] = full.opt.gravity[:] = gravity
                rigid.reset(q)
                data.qpos[:7], data.qpos[7:] = q, 0
                mujoco.mj_forward(full, data)
                pose = arm.fk(q)
                np.testing.assert_allclose(pose[:3, :3], data.body(WRIST).xmat.reshape(3, 3), atol=1e-12)
                np.testing.assert_allclose(pose[:3, 3], data.body(WRIST).xpos, atol=1e-9, rtol=0)
                mujoco.mj_fullM(full, data, inertia)
                np.testing.assert_allclose(arm.mass_matrix(q), inertia[:7, :7], atol=1e-9, rtol=0)
                expected = arm.gravity(q, gravity)
                np.testing.assert_allclose(expected, rigid.data.qfrc_bias, atol=1e-9, rtol=0)
                np.testing.assert_allclose(expected, data.qfrc_bias[:7], atol=1e-9, rtol=0)
                fingers = {}
                for joint in range(7, full.njnt):
                    value = np.dot(full.jnt_range[joint], [.31, .69])
                    data.qpos[full.jnt_qposadr[joint]] = value
                    fingers[full.joint(joint).name] = value
                mujoco.mj_forward(full, data)
                np.testing.assert_allclose(full_arm.gravity_torque(q, gravity, fingers),
                                           data.qfrc_bias[:7], atol=1e-9, rtol=0)
                self.assertFalse(any(w.number for w in (*rigid.data.warning, *data.warning)))

    def test_arm_inertias_limits_and_effort_match_urdf(self):
        import mujoco
        from h2_sim.runtime import JOINTS,TAU_MAX
        m=mujoco.MjModel.from_xml_path(str(ROOT/'models/assembled/h2_arm_sim.xml'))
        a=ArmModel(FULL);tree=URDFTree(FULL)
        for i,n in enumerate(JOINTS):
            j=tree.root.find(f"joint[@name='{n}']");name=j.find('child').get('link');mass,c,I=tree.inertias[name]
            b=m.body(name).id;q=m.body_iquat[b];R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
            self.assertAlmostEqual(m.body_mass[b],mass,places=14)
            np.testing.assert_allclose(m.body_ipos[b],c,atol=1e-15)
            np.testing.assert_allclose(R@np.diag(m.body_inertia[b])@R.T,I,atol=1e-12)
            np.testing.assert_allclose(m.jnt_range[i],[float(j.find('limit').get(k)) for k in ('lower','upper')],atol=1e-15)
        np.testing.assert_array_equal(m.actuator_ctrlrange[:,1],TAU_MAX)

    def test_motor_fields_clipping_and_delayed_command(self):
        from h2_sim.runtime import ArmSimulation,ArmSDKCommand,motor_torque,TAU_MAX
        c=ArmSDKCommand(np.ones(7),np.ones(7)*.2,np.ones(7)*3,np.ones(7)*2,np.ones(7)*.5)
        np.testing.assert_allclose(motor_torque(c,np.ones(7)*.1,np.ones(7)*.05),3.5)
        large=ArmSDKCommand.zero();large.tau=np.ones(7)*1e4
        np.testing.assert_array_equal(motor_torque(large,np.zeros(7),np.zeros(7)),TAU_MAX)
        s=ArmSimulation(config={'command_delay_s':.002});s.model.opt.gravity[:]=0
        np.testing.assert_array_equal(s.step(c),np.zeros(7));np.testing.assert_array_equal(s.step(),np.zeros(7))
        current=s.data.qpos[s.qids].copy();dq=s.data.qvel[s.dofs].copy()
        np.testing.assert_allclose(s.step(),motor_torque(c,current,dq))

    def test_nonideal_parameters_noise_and_stiction(self):
        from h2_sim.runtime import ArmSimulation,ArmSDKCommand
        cfg={'joint_damping':[.2]*7,'armature':[.01]*7,'encoder_position_std_rad':.001,
             'hand_mass_scale':1.1,'hand_inertia_scale':1.2}
        s=ArmSimulation(config=cfg);t=ArmSimulation(config=cfg)
        np.testing.assert_array_equal(s.observe()[0],t.observe()[0])
        np.testing.assert_allclose(s.model.dof_damping[:7],.2);np.testing.assert_allclose(s.model.dof_armature[:7],.01)
        nominal=ArmSimulation()
        self.assertAlmostEqual(s.model.body_mass[s.model.body('r_wrist').id]/nominal.model.body_mass[nominal.model.body('r_wrist').id],1.1)
        t=ArmSimulation(config={'coulomb_static':[2]*7,'coulomb_dynamic':[1]*7});t.model.opt.gravity[:]=0
        cmd=ArmSDKCommand.zero();cmd.tau=np.ones(7)*.1
        for _ in range(100):t.step(cmd)
        self.assertLess(max(abs(t.data.qvel)),1e-5)
        t.data.qvel[:]=.1;t.step(cmd)
        np.testing.assert_allclose(t.model.dof_frictionloss[:7],1.,atol=1e-12)

    def test_invalid_nonideal_configuration(self):
        from h2_sim.runtime import ArmSimulation,ArmSDKCommand,motor_torque
        for c in ({'command_delay_s':-.1},{'command_delay_s':.0005},{'armature':[-1]*7},
                  {'hand_mass_scale':0},{'encoder_position_std_rad':-1},{'coulomb_dynamic':[1]*7}):
            with self.assertRaises(ValueError):ArmSimulation(config=c)
        cmd=ArmSDKCommand.zero();cmd.kp=np.ones(7)*-1
        with self.assertRaises(ValueError):motor_torque(cmd,np.zeros(7),np.zeros(7))

    def test_hold_and_environment_contact(self):
        import mujoco
        path = ROOT/'models/assembled/h2_arm_sim.xml'
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertEqual(data.ncon, 0)
        q = data.qpos.copy()
        for _ in range(1000):
            mujoco.mj_forward(model, data)
            data.ctrl[:] = data.qfrc_bias + 2*(q-data.qpos) - .1*data.qvel
            mujoco.mj_step(model, data)
        self.assertFalse(any(w.number for w in data.warning))
        self.assertLess(max(abs(data.qpos-q)), 1e-8)
        xml = ET.parse(path).getroot()
        p = data.xipos[model.body('r_wrist').id]
        ET.SubElement(xml.find('worldbody'), 'geom', type='sphere', size='.02', pos=' '.join(map(str, p)),
                      contype='2', conaffinity='1')
        other = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
        data = mujoco.MjData(other)
        mujoco.mj_forward(other, data)
        self.assertGreater(data.ncon, 0)

    @unittest.skipUnless(all((ROOT/'models/h2/meshes'/f'{n}.stl').exists() for n in
                        ('torso_link','right_shoulder_pitch_link','right_shoulder_roll_link','right_shoulder_yaw_link',
                         'right_elbow_link','right_wrist_roll_link','right_wrist_pitch_link','right_wrist_yaw_link'))
                         and (ROOT/'models/wuji_hand2/vendor/meshes/right/r_mount.STL').exists(),
                         'optional H2 / Wuji mesh cache absent')
    def test_cached_official_mjcf_and_mesh_models(self):
        import mujoco
        source=mujoco.MjModel.from_xml_path(str(ROOT/'models/wuji_hand2/vendor/mjcf/right.xml'));d=mujoco.MjData(source);mujoco.mj_forward(source,d)
        tree=URDFTree(SOURCE);mass,com,I=tree.aggregate('r_mount')
        self.assertAlmostEqual(sum(source.body_mass),mass,places=12)
        np.testing.assert_allclose(d.subtree_com[source.body('r_mount').id],com,atol=1e-6,rtol=0)
        for path, dofs in [(RIGID, 31), (FULL, 51), (ROOT/'models/assembled/h2_arm_visual.xml', 7)]:
            model = mujoco.MjModel.from_xml_path(str(path))
            self.assertEqual(model.nq, dofs)
            self.assertNotIn('r_mount', [model.body(i).name for i in range(model.nbody)])
            self.assertNotIn('r_mount', [model.mesh(i).name for i in range(model.nmesh)])
            if path.name.endswith('visual.xml'):
                self.assertGreater(model.mesh('r_mount_neck').id, 0)
                self.assertAlmostEqual(model.body('r_mount_neck').mass[0], NECK['neck']['estimated_mass_kg'])


if __name__=='__main__':unittest.main()
