"""Offline invariants run on system Python; MuJoCo checks run in the sim venv."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from h2_accuracy.kinematics import ArmModel,resolve_offset
from h2_accuracy.urdf_dynamics import URDFTree,inertial
from build_h2_wuji2_model import integrated,load_config,DEFAULT_CONFIG,build,mount_pose
FULL=ROOT/'assets/h2_wuji2/H2_wuji_hand2.urdf'
RIGID=ROOT/'assets/h2_wuji2/H2_wuji_hand2_rigid.urdf'
SOURCE=ROOT/'assets/wuji_hand2/source/right.urdf'
HAS_MUJOCO=importlib.util.find_spec('mujoco') is not None


class WujiOfflineTests(unittest.TestCase):
    def test_sources_and_h2_baseline_hash(self):
        self.assertEqual(hashlib.sha256((ROOT/'assets/h2_official/H2.urdf').read_bytes()).hexdigest(),
                         'ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571')
        lock=json.loads((ROOT/'assets/wuji_hand2/source_manifest.json').read_text())
        for name in ('urdf/right.urdf','mjcf/right.xml'):
            expected=next(v['sha256'] for v in lock['files'] if v['path']==name)
            self.assertEqual(hashlib.sha256((SOURCE.parent/Path(name).name).read_bytes()).hexdigest(),expected)

    def test_all_h2_kinematics_inertias_preserved(self):
        source=ET.parse(ROOT/'assets/h2_official/H2.urdf').getroot();target=ET.parse(FULL).getroot()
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
        for a,b,c in zip(source.aggregate('r_mount'),full.aggregate('r_mount'),rigid.aggregate('r_mount')):
            np.testing.assert_allclose(a,b,atol=1e-15,rtol=0)
            np.testing.assert_allclose(a,c,atol=1e-15,rtol=0)
        self.assertAlmostEqual(source.aggregate('r_mount')[0],.6878,places=14)
        self.assertEqual(sum(j.get('type')=='revolute' for j in full.root.findall('joint')),
                         sum(j.get('type')=='revolute' for j in rigid.root.findall('joint'))+20)

    def test_mount_axes_anatomy_and_tcp(self):
        arm=ArmModel(FULL);T=np.linalg.solve(arm.fk(np.zeros(7),'right_wrist_yaw_link'),arm.fk(np.zeros(7),'r_mount'))
        np.testing.assert_allclose(T[:3,:3],[[0,0,-1],[0,1,0],[1,0,0]],atol=1e-15)
        np.testing.assert_allclose(T[:3,3],[.05453267693519592,0,-.00017221],atol=1e-15)
        p=URDFTree(SOURCE).poses('r_mount')[0]
        thumb=T[:3,:3]@p['r_thumb_tip'][:3,3]
        middle=T[:3,:3]@p['r_middle_finger_tip'][:3,3]
        self.assertGreater(thumb[2],middle[2]+.09)
        self.assertGreater(middle[0],.20)
        np.testing.assert_allclose(arm.fk(np.zeros(7),'r_mount'),arm.fk(np.zeros(7),'wuji_right_mount'),atol=1e-15)
        resolve_offset({'tcp_link':'wuji_right_palm','T_tcp_rb':{'xyz_m':[0,0,0],'quat_xyzw':[0,0,0,1]}},arm)
        with self.assertRaises(ValueError):arm.fk(np.zeros(7),'r_thumb_tip')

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

    def test_adapter_change_and_added_mass(self):
        c=load_config(DEFAULT_CONFIG);tree=URDFTree(integrated(c));base=tree.aggregate('r_mount')[0]
        d=copy.deepcopy(c);d['adapter_thickness_m']+=.012
        T1=tree.poses('right_wrist_yaw_link')[0]['r_mount'];T2=URDFTree(integrated(d)).poses('right_wrist_yaw_link')[0]['r_mount']
        np.testing.assert_allclose(T2[:3,3]-T1[:3,3],[.012,0,0],atol=1e-15)
        c['adapter_mass_kg']=.1;tree=URDFTree(integrated(c));self.assertAlmostEqual(tree.aggregate('r_mount')[0],base+.1)
        m,com,I=tree.inertias['h2_wuji_adapter'];T=mount_pose(c)
        np.testing.assert_allclose(T[:3,:3]@com+T[:3,3],c['adapter_com_parent_m'],atol=1e-15)
        self.assertTrue(np.all(np.linalg.eigvalsh(I)>0))

    def test_rebuild_offline_is_equivalent(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(output_root=tmp)
            for rel in ('assets/h2_wuji2/H2_wuji_hand2.urdf','assets/h2_wuji2/H2_wuji_hand2_rigid.urdf',
                        'sim/h2_right_arm_wuji2.xml','sim/h2_right_arm_wuji2_full.xml','assets/h2_wuji2/inertial_summary.json'):
                actual,expected=Path(tmp)/rel,ROOT/rel
                if rel.endswith(('.urdf','.xml')):
                    self.assertNotIn(b'<mesh ',actual.read_bytes())
                    a,b=list(ET.parse(actual).iter()),list(ET.parse(expected).iter())
                    self.assertEqual(len(a),len(b))
                    for x,y in zip(a,b):
                        self.assertEqual(x.tag,y.tag);self.assertEqual(x.attrib.keys(),y.attrib.keys())
                        for key in x.attrib:
                            try:
                                v,w=[float(v) for v in x.get(key).split()],[float(v) for v in y.get(key).split()]
                            except ValueError:self.assertEqual(x.get(key),y.get(key))
                            else:np.testing.assert_allclose(v,w,atol=1e-14,rtol=1e-14)
                else:
                    a,b=json.loads(actual.read_text()),json.loads(expected.read_text())
                    for key in ('hand_mass_kg','hand_com_mount_m','hand_inertia_com_mount_kg_m2','T_wrist_mount'):
                        np.testing.assert_allclose(a[key],b[key],atol=1e-14,rtol=1e-14)

    def test_bad_gravity_and_joint_inputs(self):
        arm=ArmModel(FULL)
        for q in ([0]*6,[0]*6+[float('nan')]):
            with self.assertRaises(ValueError):arm.gravity_torque(q)
        with self.assertRaises(ValueError):arm.gravity_torque(np.zeros(7),[0,0,float('inf')])
        with self.assertRaises(ValueError):arm.gravity_torque(np.zeros(7),finger_q={'right_elbow_joint':1})
        with self.assertRaises(ValueError):ArmModel(ROOT/'config/h2_right_arm_kinematics.yaml').gravity_torque(np.zeros(7))


@unittest.skipUnless(HAS_MUJOCO,'MuJoCo optional: use .venv/bin/python for physics tests')
class WujiPhysicsTests(unittest.TestCase):
    def test_random_fk_gravity_com_and_inertia(self):
        from validate_h2_wuji2 import validate
        result=validate(20)
        self.assertEqual(result['warnings'],[])

    def test_arm_inertias_limits_and_effort_match_urdf(self):
        import mujoco
        from h2_sim.runtime import JOINTS,TAU_MAX
        m=mujoco.MjModel.from_xml_path(str(ROOT/'sim/h2_right_arm_wuji2.xml'))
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
        self.assertAlmostEqual(s.model.body_mass[s.model.body('r_mount').id]/nominal.model.body_mass[nominal.model.body('r_mount').id],1.1)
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

    def test_full_hand_hold_and_environment_contact(self):
        import mujoco
        m=mujoco.MjModel.from_xml_path(str(ROOT/'sim/h2_right_arm_wuji2_full.xml'));d=mujoco.MjData(m)
        mujoco.mj_forward(m,d);self.assertEqual(d.ncon,0)
        q=d.qpos.copy()
        for _ in range(1000):
            mujoco.mj_forward(m,d)
            d.ctrl[:]=np.clip(d.qfrc_bias+2*(q-d.qpos)-.1*d.qvel,m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
            mujoco.mj_step(m,d)
        self.assertFalse(any(w.number for w in d.warning))
        self.assertLess(max(abs(d.qpos-q)),1e-8)
        xml=ET.parse(ROOT/'sim/h2_right_arm_wuji2.xml').getroot()
        # An external contact object at palm COM: collision masks must permit contact.
        p=d.xipos[m.body('r_wrist').id]
        ET.SubElement(xml.find('worldbody'),'geom',type='sphere',size='.02',pos=' '.join(map(str,p)),contype='2',conaffinity='1')
        other=mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'));data=mujoco.MjData(other)
        mujoco.mj_forward(other,data);self.assertGreater(data.ncon,0)

    @unittest.skipUnless(all((ROOT/'assets/h2_official/meshes'/f'{n}.stl').exists() for n in
                        ('torso_link','right_shoulder_pitch_link','right_shoulder_roll_link','right_shoulder_yaw_link',
                         'right_elbow_link','right_wrist_roll_link','right_wrist_pitch_link','right_wrist_yaw_link'))
                         and (ROOT/'assets/wuji_hand2/vendor/meshes/right/r_mount.STL').exists(),
                         'optional H2 / Wuji mesh cache absent')
    def test_cached_official_mjcf_and_mesh_models(self):
        import mujoco
        source=mujoco.MjModel.from_xml_path(str(ROOT/'assets/wuji_hand2/vendor/mjcf/right.xml'));d=mujoco.MjData(source);mujoco.mj_forward(source,d)
        tree=URDFTree(SOURCE);mass,com,I=tree.aggregate('r_mount')
        self.assertAlmostEqual(sum(source.body_mass),mass,places=12)
        np.testing.assert_allclose(d.subtree_com[source.body('r_mount').id],com,atol=1e-6,rtol=0)
        with tempfile.TemporaryDirectory() as tmp:
            build(output_root=tmp,meshes=True)
            for rel in ('assets/h2_wuji2/generated/H2_wuji_hand2.urdf',
                        'assets/h2_wuji2/generated/H2_wuji_hand2_rigid.urdf'):
                model=mujoco.MjModel.from_xml_path(str(Path(tmp)/rel))
                self.assertIn(model.nq,(31,51))
            for name in ('h2_right_arm_wuji2.xml','h2_right_arm_wuji2_full.xml'):
                m=mujoco.MjModel.from_xml_path(str(Path(tmp)/'sim/generated'/name));d=mujoco.MjData(m)
                for _ in range(100):
                    mujoco.mj_forward(m,d);d.ctrl[:]=d.qfrc_bias;mujoco.mj_step(m,d)
                self.assertFalse(any(w.number for w in d.warning))
                self.assertTrue(np.isfinite(d.qpos).all())


if __name__=='__main__':unittest.main()
