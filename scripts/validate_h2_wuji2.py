#!/usr/bin/env python3
"""Independent MuJoCo cross-checks; deterministic random configurations and poses."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from h2_accuracy.kinematics import ArmModel
from h2_accuracy.urdf_dynamics import URDFTree
from h2_sim.runtime import ArmSimulation,ArmSDKCommand


def validate(samples=100):
    warnings=[]
    mujoco.set_mju_user_warning(lambda message: warnings.append(message))
    try:
        a=ArmModel(ROOT/'assets/h2_wuji2/H2_wuji_hand2.urdf')
        ar=ArmModel(ROOT/'assets/h2_wuji2/H2_wuji_hand2_rigid.urdf')
        models=[mujoco.MjModel.from_xml_path(str(ROOT/'sim'/f)) for f in
                ('h2_right_arm_wuji2.xml','h2_right_arm_wuji2_full.xml')]
        data=[mujoco.MjData(m) for m in models]
        rng=np.random.default_rng(20261203)
        errors=dict(fk_position_m=0.,fk_rotation_matrix=0.,gravity_bias_nm=0.,gravity_inverse_nm=0.,
                    locked_hand_mass_matrix=0.,rigid_full_gravity_nm=0.,hand_mass_kg=0.,hand_com_m=0.,hand_inertia_kg_m2=0.)
        frames=('right_wrist_yaw_link','r_mount','r_wrist','wuji_right_palm','wuji_right_mount')
        mass,com,I=URDFTree(ROOT/'assets/h2_wuji2/H2_wuji_hand2.urdf').aggregate('r_mount')
        official_mass=URDFTree(ROOT/'assets/wuji_hand2/source/right.urdf').aggregate('r_mount')[0]
        for i in range(samples):
            q=rng.uniform(models[0].jnt_range[:7,0]+.05,models[0].jnt_range[:7,1]-.05)
            # Change torso orientation, so a wrong gravity-frame convention cannot pass.
            R=Rotation.from_euler('xyz',rng.uniform(-.4,.4,3)).as_matrix() if i%2 else np.eye(3)
            quat=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
            g=R.T @ np.array([0.,0.,-9.81])
            biases=[]; matrices=[]
            for m,d in zip(models,data):
                m.body_quat[m.body('torso_link').id]=quat
                d.qpos[:7]=q;d.qpos[7:]=0;d.qvel[:]=0;d.qacc[:]=0
                mujoco.mj_forward(m,d)
                for name in frames:
                    T=a.fk(q,name);b=m.body(name).id
                    errors['fk_position_m']=max(errors['fk_position_m'],float(np.linalg.norm(R@T[:3,3]-d.xpos[b])))
                    errors['fk_rotation_matrix']=max(errors['fk_rotation_matrix'],float(np.max(abs(R@T[:3,:3]-d.xmat[b].reshape(3,3)))))
                gravity=a.gravity_torque(q,g)
                errors['gravity_bias_nm']=max(errors['gravity_bias_nm'],float(max(abs(gravity-d.qfrc_bias[:7]))))
                biases.append(d.qfrc_bias[:7].copy())
                d.qacc[:]=0;mujoco.mj_inverse(m,d)
                errors['gravity_inverse_nm']=max(errors['gravity_inverse_nm'],float(max(abs(gravity-d.qfrc_inverse[:7]))))
                M=np.zeros((m.nv,m.nv));mujoco.mj_fullM(m,d,M)
                matrices.append(M[:7,:7].copy())
                b=m.body('r_mount').id
                ids=[]
                for k in range(b,m.nbody):
                    j=k
                    while j and j!=b:j=m.body_parentid[j]
                    if j==b:ids.append(k)
                total=sum(m.body_mass[k] for k in ids)
                center=sum(m.body_mass[k]*d.xipos[k] for k in ids)/total
                local=d.xmat[b].reshape(3,3).T@(center-d.xpos[b])
                errors['hand_mass_kg']=max(errors['hand_mass_kg'],abs(total-mass))
                errors['hand_com_m']=max(errors['hand_com_m'],float(np.linalg.norm(local-com)))
                tensor=np.zeros((3,3))
                for k in ids:
                    Q=d.ximat[k].reshape(3,3);delta=d.xipos[k]-center
                    tensor+=Q@np.diag(m.body_inertia[k])@Q.T+m.body_mass[k]*(delta@delta*np.eye(3)-np.outer(delta,delta))
                B=d.xmat[b].reshape(3,3)
                errors['hand_inertia_kg_m2']=max(errors['hand_inertia_kg_m2'],float(np.max(abs(B.T@tensor@B-I))))
            errors['locked_hand_mass_matrix']=max(errors['locked_hand_mass_matrix'],float(np.max(abs(matrices[0]-matrices[1]))))
            errors['rigid_full_gravity_nm']=max(errors['rigid_full_gravity_nm'],float(max(abs(biases[0]-biases[1]))),float(max(abs(a.gravity_torque(q,g)-ar.gravity_torque(q,g)))))
            # Articulated hand validation at genuinely different finger poses.
            m,d=models[1],data[1]
            d.qpos[7:]=rng.uniform(m.jnt_range[7:,0]+.05,m.jnt_range[7:,1]-.05)
            mujoco.mj_forward(m,d)
            fq={m.joint(k).name:float(d.qpos[m.jnt_qposadr[k]]) for k in range(7,m.njnt)}
            errors['gravity_bias_nm']=max(errors['gravity_bias_nm'],float(max(abs(a.gravity_torque(q,g,fq)-d.qfrc_bias[:7]))))
        # Free fall: gravity must accelerate an unpowered arm, then controlled hold.
        s=ArmSimulation();q=np.array([-.3,-.25,.2,.6,.1,.1,-.1]);s.reset(q)
        for _ in range(100):s.step()
        free_fall=float(max(abs(s.data.qpos[s.qids]-q)))
        s.reset(q)
        c=ArmSDKCommand(q,np.zeros(7),s.config['kp'],s.config['kd'],ar.gravity_torque(q))
        for _ in range(5000):s.step(c)
        hold=float(max(abs(s.data.qpos[s.qids]-q)))
        assert free_fall>1e-4 and hold<1e-8,(free_fall,hold)
        limits=dict(fk_position_m=1e-9,fk_rotation_matrix=1e-9,gravity_bias_nm=1e-6,gravity_inverse_nm=1e-6,
                    locked_hand_mass_matrix=1e-8,rigid_full_gravity_nm=1e-6,hand_mass_kg=1e-6,hand_com_m=1e-6,hand_inertia_kg_m2=1e-9)
        for name,limit in limits.items():assert errors[name]<limit,(name,errors[name],limit)
        assert not warnings,warnings
        return dict(mujoco_version=mujoco.__version__,random_samples=samples,seed=20261203,max_errors=errors,
                    hand_mass_kg=official_mass,attached_load_mass_kg=URDFTree(ROOT/'assets/h2_wuji2/H2_wuji_hand2.urdf').aggregate('right_wrist_yaw_link')[0]-URDFTree(ROOT/'assets/h2_wuji2/H2_wuji_hand2.urdf').inertias['right_wrist_yaw_link'][0],model_mass_including_fixed_torso_kg=float(sum(models[0].body_mass)),
                    arm_and_hand_mass_excluding_fixed_torso_kg=float(sum(models[0].body_mass)-models[0].body_mass[models[0].body('torso_link').id]),
                    free_fall_0_1s_displacement_rad=free_fall,hold_5s_error_rad=hold,warnings=warnings)
    finally:mujoco.set_mju_user_warning(None)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--samples',type=int,default=100)
    p.add_argument('--output',type=Path);a=p.parse_args()
    if a.samples<1:p.error('--samples must be positive')
    result=validate(a.samples);text=json.dumps(result,indent=2);print(text)
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(text+'\n')


if __name__=='__main__':main()
