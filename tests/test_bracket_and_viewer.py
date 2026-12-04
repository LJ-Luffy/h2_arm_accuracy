"""Independent CAD assembly invariants plus optional OCP and real EGL smoke tests."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts/tools'))
from h2_accuracy.urdf_dynamics import URDFTree
from h2_accuracy.kinematics import read_offset
from h2_control.geometry import ray_triangles
CAD=json.loads((ROOT/'models/bracket/assembly.json').read_text())

class BracketOfflineTests(unittest.TestCase):
    def test_original_bytes(self):
        for k,name in [('wrist_clamp','right_wrist_yaw_link_01_clamp.STEP'),('marker_holder','laser_ball_acctachment.STEP')]:
            self.assertEqual(hashlib.sha256((ROOT/'models/bracket'/name).read_bytes()).hexdigest(),CAD['parts'][k]['sha256'])
        self.assertEqual(CAD['parts']['marker_holder']['sha256'],
                         '5187e43c4537d5ecedb04ee2a35cc8862aecf7bb19625f620d64ab39c5e92db6')

    def test_whole_robot_datum_and_registration(self):
        base=URDFTree(ROOT/'models/h2/H2.urdf').poses('pelvis')[0]['right_wrist_yaw_link']
        np.testing.assert_allclose(base@CAD['T_wrist_clamp'],np.eye(4),atol=1e-14)
        a=CAD['wrist_registration'];self.assertGreater(a['matching_vertices'],100)
        self.assertLess(a['matching_vertex_max_mm'],.001)
        self.assertLess(a['max_sampled_penetration_mm'],.11)
        # This model intentionally must not claim mathematically zero interference.
        self.assertGreater(a['max_sampled_penetration_mm'],.09)

    def test_every_mating_candidate_independently(self):
        self.assertEqual(len(CAD['candidates']),12)
        for c in CAD['candidates']:
            T=np.array(c['T_clamp_holder']);p=np.array(c['holder_hole_centers_native_mm'])
            mapped=p@T[:3,:3].T+1000*T[:3,3]
            target=np.array(c['clamp_hole_centers_native_mm'])
            error=np.linalg.norm(mapped[:,None]-target[None,:],axis=2)
            self.assertLess(error.min(1).max(),.0001)
            np.testing.assert_allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(T[:3,:3]),1,places=10)
            self.assertEqual(c['clamp_diameter_mm'],3.6)
            self.assertEqual(c['holder_diameter_mm'],3.4)

    def test_sphere_center_formula_and_rb_origin(self):
        cfg=yaml.safe_load((ROOT/'config/mount_and_markers.yaml').read_text())['bracket'];T=np.array(CAD['T_wrist_holder'])
        self.assertEqual(cfg['marker_diameter_mm'], 15.0)
        self.assertEqual(cfg['marker_mass_kg'], .002)
        seats = {'M1': [-26, 15, -6], 'M2': [-26, 15, 28],
                 'M3': [26, 15, -6], 'M4': [26, 45, 6]}
        centers = {}
        for name, m in CAD['markers'].items():
            np.testing.assert_allclose(m['seat_holder_mm'], seats[name], atol=1e-10)
            h=cfg['marker_base_height_mm']+cfg['marker_diameter_mm']/2+cfg['marker_center_correction_mm']
            p=(np.array(m['seat_holder_mm'])+h*np.array(m['axis_holder']))*.001
            expected=T[:3,:3]@p+T[:3,3]
            np.testing.assert_allclose(expected,m['center_wrist_m'],atol=1e-14)
            centers[name] = expected
        edge_lengths = {'M1-M2': 34, 'M1-M3': 52, 'M1-M4': np.sqrt(3748), 'M2-M3': np.sqrt(3860),
                        'M2-M4': np.sqrt(4088), 'M3-M4': np.sqrt(1044)}
        self.assertEqual(CAD['pair_distances_mm'].keys(), edge_lengths.keys())
        for pair, expected in edge_lengths.items():
            left, right = pair.split('-')
            self.assertAlmostEqual(1000 * np.linalg.norm(centers[left] - centers[right]), expected)
            self.assertAlmostEqual(CAD['pair_distances_mm'][pair], expected)
        _,offset=read_offset(ROOT/'config/mount_and_markers.yaml')
        points = np.array(list(centers.values()))
        np.testing.assert_allclose(offset[:3,3],points.mean(0),atol=1e-14)
        np.testing.assert_array_equal(offset[:3,:3], np.eye(3))
        self.assertTrue(np.all(points[:, 1] < 0))
        self.assertGreater(np.linalg.svd(points - points.mean(0), compute_uv=False)[-1], .009)

    def test_mass_properties_in_both_urdfs(self):
        for filename in ('H2_wuji_hand2.urdf','H2_wuji_hand2_rigid.urdf'):
            tree=URDFTree(ROOT/'models/assembled'/filename)
            for n,p in CAD['parts'].items():
                m,c,I=tree.inertias[n]
                self.assertAlmostEqual(m,p['volume_mm3']*1.24e-6,places=12)
                np.testing.assert_allclose(c,p['com_m'],atol=1e-14)
                np.testing.assert_allclose(I,p['inertia_com_kg_m2'],atol=1e-14)
                self.assertTrue((np.linalg.eigvalsh(I)>0).all())
            self.assertAlmostEqual(tree.aggregate('right_wrist_yaw_link')[0] - tree.inertias['right_wrist_yaw_link'][0],
                                   .7364205433621871, places=12)
            for name in CAD['markers']:
                link = 'marker_' + name
                for tag in ('visual', 'collision'):
                    self.assertEqual(float(tree.links[link].find(f'{tag}/geometry/sphere').get('radius')), .0075)
                mass, center, inertia = tree.inertias[link]
                self.assertEqual(mass, .002)
                np.testing.assert_array_equal(center, np.zeros(3))
                np.testing.assert_allclose(inertia, np.eye(3) * .4 * .002 * .0075**2, rtol=0, atol=1e-15)
        self.assertEqual(CAD['selected_mount'], 'negative_y_rear_center')
        self.assertGreater(CAD['clearance_lower_bounds_mm']['holder_to_wrist_mm'], 3)
        self.assertGreater(CAD['clearance_lower_bounds_mm']['holder_to_neck_mm'], 17)
        self.assertGreater(CAD['clearance_lower_bounds_mm']['holder_to_hand_mm'], 28)
        self.assertGreater(CAD['clearance_lower_bounds_mm']['holder_to_cable_exits_mm'], 29)
        self.assertLess(CAD['brep_mating_check']['common_volume_mm3'], 1e-6)
        self.assertLess(CAD['brep_mating_check']['surface_distance_mm'], 1e-6)

    def test_batched_clearance_against_scalar_sat(self):
        from h2_control.model import ArmKinematics
        from h2_control.geometry import SafetyGeometry,box_gap
        geo=SafetyGeometry(ArmKinematics())
        for q in np.random.default_rng(49).uniform(-.3,.3,(3,7)):
            boxes=geo.moving_boxes(q)
            gaps=[box_gap(b,s) for i,_,b in boxes for n,s in zip(geo.body_names,geo.static) if not(i<2 and n=='torso_link')]
            gaps += [box_gap(b,c) for i,_,b in boxes for j,_,c in boxes if (i<=2 and j>=5) or (i==3 and j==6)]
            self.assertAlmostEqual(geo.clearance(q),min(gaps),places=12)

    def test_optical_ray_hole_and_finite_segment(self):
        # A square on x=0; rays outside or ending before it must remain clear.
        tri=np.array([[[0,-1,-1],[0,1,-1],[0,1,1]],[[0,-1,-1],[0,1,1],[0,-1,1]]])
        self.assertTrue(ray_triangles(np.array([-2,0,0]),np.array([2,0,0]),tri))
        self.assertFalse(ray_triangles(np.array([-2,2,0]),np.array([2,2,0]),tri))
        self.assertFalse(ray_triangles(np.array([-2,0,0]),np.array([-1,0,0]),tri))

@unittest.skipUnless(importlib.util.find_spec('OCP'),'STEP parser is venv-only')
class BRepTests(unittest.TestCase):
    def test_exact_brep_mass_and_hole_sections(self):
        from parse_bracket_cad import read_step,extract,holes,FILES
        for k,filename in FILES.items():
            props,faces,mesh=extract(read_step(ROOT/'models/bracket'/filename))
            self.assertAlmostEqual(props['volume_mm3'],CAD['parts'][k]['volume_mm3'],places=7)
            np.testing.assert_allclose(props['com_native_mm'],CAD['parts'][k]['com_native_mm'],atol=1e-10)
            h=holes(faces)
            if k=='marker_holder':
                seats=[x for x in h if abs(x['diameter_mm']-2.4)<1e-6]
                fixing=[x for x in h if abs(x['diameter_mm']-3.4)<1e-6]
                self.assertEqual(len(seats),4);self.assertEqual(len(fixing),4)
                np.testing.assert_allclose([x['depth_mm'] for x in fixing],5,atol=1e-10)
                measured=np.array([x['axis_point_mm'] for x in fixing])
                for c in CAD['candidates']:
                    source=np.array(c['holder_hole_centers_native_mm'])
                    distances=np.linalg.norm(source[:,None]-measured[None,:],axis=2)
                    self.assertLess(distances.min(1).max(),1e-9)
                    self.assertEqual(len(set(distances.argmin(1))),4)

@unittest.skipUnless(importlib.util.find_spec('mujoco'),'MuJoCo is venv-only')
class ViewerTests(unittest.TestCase):
    def test_playback_holds_each_target_for_three_seconds(self):
        from h2_sim.viewer import Playback

        playback = Playback()
        self.assertEqual((playback.settle_s, playback.window_s), (2., 1.))
        self.assertAlmostEqual((playback.total_ticks - playback.move_ticks) * playback.plant.model.opt.timestep, 3.)

    @unittest.skipUnless(os.environ.get('DISPLAY'), '需要桌面显示服务')
    def test_desktop_window_closes_cleanly(self):
        env = dict(os.environ)
        env.pop('MUJOCO_GL', None)
        proc = subprocess.run(
            [sys.executable, str(ROOT/'scripts/view_sim.py'), '--stage', 'demo', '--duration', '.25'],
            env=env, cwd=ROOT, capture_output=True, text=True, timeout=45,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn('"simulation_seconds"', proc.stdout)

    def test_real_headless_png_and_mp4(self):
        from PIL import Image
        import imageio.v2 as imageio
        with tempfile.TemporaryDirectory() as temp:
            png=Path(temp)/'frame.png';mp4=Path(temp)/'clip.mp4'
            env=dict(os.environ,MUJOCO_GL='egl');env.pop('DISPLAY',None)
            r=subprocess.run([sys.executable,str(ROOT/'scripts/view_sim.py'),'--stage','demo','--snapshot',str(png),'--record',str(mp4),'--duration','.3','--width','640','--height','480','--fps','10'],env=env,cwd=ROOT,capture_output=True,text=True,timeout=90)
            self.assertEqual(r.returncode,0,r.stdout+r.stderr)
            self.assertNotIn('warning',r.stderr.lower())
            a=np.asarray(Image.open(png));self.assertEqual(a.shape,(480,640,3));self.assertGreater(a.std(),15)
            reader=imageio.get_reader(mp4);frame=reader.get_data(0);reader.close()
            self.assertEqual(frame.shape,(480,640,3));self.assertGreater(mp4.stat().st_size,5000)

    def test_scene_frames_and_same_gravity_as_analytic(self):
        import mujoco
        from h2_control.model import ArmKinematics
        m=mujoco.MjModel.from_xml_path(str(ROOT/'models/assembled/h2_arm_visual.xml'));d=mujoco.MjData(m)
        arm=ArmKinematics();q=np.array([-.7,-.5,.2,.4,-.3,.1,.4]);d.qpos[:]=q;mujoco.mj_forward(m,d)
        np.testing.assert_allclose(d.qfrc_bias,arm.gravity(q),atol=1e-12)
        for name in ('head_pitch_link','left_hand_link','wrist_clamp','marker_holder'):self.assertGreater(m.body(name).id,0)
        self.assertEqual(m.nq,7)
        T=arm.fk(q)
        for name,p in CAD['markers'].items():
            expected=T[:3,:3]@p['center_wrist_m']+T[:3,3]
            np.testing.assert_allclose(d.xpos[m.body('marker_'+name).id],expected,atol=1e-12)

    def test_sphere_geometry_and_inertia_in_both_mujoco_scenes(self):
        import mujoco

        for filename in ('h2_arm_sim.xml', 'h2_arm_visual.xml'):
            model = mujoco.MjModel.from_xml_path(str(ROOT / 'models/assembled' / filename))
            for name, marker in CAD['markers'].items():
                body = model.body('marker_' + name)
                geom = model.geom('marker_' + name + '_sphere')
                self.assertEqual(geom.type[0], mujoco.mjtGeom.mjGEOM_SPHERE)
                self.assertEqual(geom.size[0], .0075)
                self.assertEqual(body.mass[0], .002)
                np.testing.assert_allclose(body.inertia, np.full(3, .4 * .002 * .0075**2), atol=1e-15)
                np.testing.assert_allclose(body.pos, marker['center_wrist_m'], atol=1e-12)

if __name__=='__main__':unittest.main()
