#!/usr/bin/env python3
"""Compare all twelve CAD-compatible mounts on a reproducible pose set."""
from pathlib import Path
import sys,json,yaml,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from h2_control.model import ArmKinematics
from h2_control.geometry import SafetyGeometry

def main():
    a=json.loads((ROOT/'assets/bracket_cad/assembly.json').read_text())
    wp=json.loads((ROOT/'config/waypoints_h2_wuji2.json').read_text())
    cams=yaml.safe_load((ROOT/'config/cameras_sim.yaml').read_text())['cameras']
    geo=SafetyGeometry(ArmKinematics());original=geo.optical_meshes['marker_holder'].copy()
    current=np.array(a['T_wrist_holder']);rows=[]
    markers=np.array([v['center_wrist_m'] for v in a['markers'].values()])
    poses=sum([wp[k] for k in ('rp','calib','ap')],[])
    for choice in a['candidates']:
        T=np.array(choice['T_wrist_holder'])@np.linalg.inv(current)
        geo.optical_meshes['marker_holder']=original@T[:3,:3].T+T[:3,3]
        pts=markers@T[:3,:3].T+T[:3,3]
        visible=[geo.camera_visibility(np.array(row['q_target_rad']),np.eye(4),cams,pts) for row in poses]
        valid=sum(v.sum(0).min()>=2 and v.sum(1).min()>=3 for v in visible)
        row=dict(id=choice['id'],viable_reference_poses=int(valid),visible_camera_marker_pairs=int(np.sum(visible)),
            reference_pose_count=len(poses),max_alignment_residual_mm=max(choice['coaxial_residual_mm']),
            cable_clearance='Cable geometry unavailable; rear-facing holder avoids hand envelope, visually check on hardware')
        print(row,flush=True);rows.append(row)
    (ROOT/'assets/bracket_cad/mount_comparison.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__': main()
