#!/usr/bin/env python3
"""Run a gravity-compensated hold, headless by default; optional passive viewer."""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from h2_sim.runtime import ArmSimulation, ArmSDKCommand
from h2_accuracy.kinematics import ArmModel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds', type=float, default=5)
    p.add_argument('--config', type=Path)
    p.add_argument('--model', type=Path, default=ROOT/'sim/h2_right_arm_wuji2.xml')
    p.add_argument('--viewer', action='store_true')
    a=p.parse_args()
    if not np.isfinite(a.seconds) or a.seconds<=0:p.error('--seconds must be positive')
    s=ArmSimulation(a.model,a.config)
    q=np.array([-.3,-.25,.2,.6,.1,.1,-.1]);s.reset(q)
    arm=ArmModel(ROOT/'assets/h2_wuji2/H2_wuji_hand2_rigid.urdf')
    command=ArmSDKCommand(q,np.zeros(7),s.config['kp'],s.config['kd'],arm.gravity_torque(q))
    def run(viewer=None):
        for _ in range(round(a.seconds/s.model.opt.timestep)):
            start=time.monotonic();s.step(command)
            if viewer:
                if not viewer.is_running():break
                viewer.sync();time.sleep(max(0,s.model.opt.timestep-(time.monotonic()-start)))
        print(f't={s.data.time:.3f}s; max hold error={max(abs(s.data.qpos[s.qids]-q)):.3e} rad; warnings=0')
    if a.viewer:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(s.model,s.data) as viewer:run(viewer)
    else:run()


if __name__=='__main__':main()
