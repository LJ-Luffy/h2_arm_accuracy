#!/usr/bin/env python3
"""从原始 STEP 提取孔位、惯量、装配网格和反光球偏移。"""
from pathlib import Path
import hashlib
import json
import sys
import itertools
import numpy as np
import yaml
from scipy.spatial import cKDTree
from OCP.STEPControl import STEPControl_Reader
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID, TopAbs_REVERSED
from OCP.TopoDS import TopoDS
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.gp import gp_Trsf
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from h2_accuracy.urdf_dynamics import URDFTree, origin
from build_models import ASSEMBLED, BRACKET, DEFAULT_CONFIG, H2, WUJI, load_config, mount_pose, neck_data

GENERATED = '# 以下球心和偏移由 scripts/tools/parse_bracket_cad.py 按 STEP 与球尺寸更新。'

FILES = {'wrist_clamp': 'right_wrist_yaw_link_01_clamp.STEP',
         'marker_holder': 'laser_ball_acctachment.STEP'}
HASHES = {'wrist_clamp':'d8ebd646f04805af8a79f7df02a3a1e7ef84a1d83b8a79d1cbe2aa6cc7d741ac',
          'marker_holder':'5187e43c4537d5ecedb04ee2a35cc8862aecf7bb19625f620d64ab39c5e92db6'}

def coord(p): return np.array(p.Coord())
def apply(T, p): return np.asarray(p) @ T[:3,:3].T + T[:3,3]
def serial(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    raise TypeError(type(x))
def save(path, data): path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=serial)+'\n')

def read_step(path):
    Interface_Static.SetCVal_s('xstep.cascade.unit','MM')
    r=STEPControl_Reader()
    if r.ReadFile(str(path)) != IFSelect_RetDone: raise ValueError(f'Cannot read {path}')
    r.TransferRoots(); shape=r.OneShape()
    if not BRepCheck_Analyzer(shape).IsValid(): raise ValueError(f'Invalid B-Rep: {path}')
    return shape

def extract(shape, linear_deflection=.04, angular_deflection=.12):
    g=GProp_GProps(); BRepGProp.VolumeProperties_s(shape,g)
    I=g.MatrixOfInertia()
    box=Bnd_Box(); BRepBndLib.AddOptimal_s(shape,box,False,False)
    e=TopExp_Explorer(shape,TopAbs_SOLID); count=0
    while e.More(): count+=1; e.Next()
    props=dict(volume_mm3=g.Mass(),com_native_mm=coord(g.CentreOfMass()),
               volume_inertia_com_mm5=np.array([[I.Value(i,j) for j in range(1,4)] for i in range(1,4)]),
               bounds_native_mm=np.array([coord(box.CornerMin()),coord(box.CornerMax())]),solid_count=count)
    faces=[]; vertices=[]; triangles=[]
    BRepMesh_IncrementalMesh(shape,linear_deflection,False,angular_deflection,False)
    e=TopExp_Explorer(shape,TopAbs_FACE)
    while e.More():
        f=TopoDS.Face_s(e.Current()); a=BRepAdaptor_Surface(f); g=GProp_GProps()
        BRepGProp.SurfaceProperties_s(f,g); typ=a.GetType()
        rec=dict(id=len(faces),surface=str(typ).split('.')[-1],area_mm2=g.Mass(),
                 center_mm=coord(g.CentreOfMass()),reversed=f.Orientation()==TopAbs_REVERSED)
        if typ == GeomAbs_Cylinder:
            c=a.Cylinder(); rec.update(radius_mm=c.Radius(),axis=coord(c.Axis().Direction()),
                location_mm=coord(c.Location()),uv=[a.FirstUParameter(),a.LastUParameter(),a.FirstVParameter(),a.LastVParameter()])
        elif typ == GeomAbs_Plane:
            p=a.Plane();rec.update(normal=coord(p.Axis().Direction())*(-1 if rec['reversed'] else 1),
                                  location_mm=coord(p.Location()))
        faces.append(rec)
        loc=TopLoc_Location(); tri=BRep_Tool.Triangulation_s(f,loc)
        if tri:
            start=len(vertices)
            vertices.extend(coord(tri.Node(i).Transformed(loc.Transformation())) for i in range(1,tri.NbNodes()+1))
            for i in range(1,tri.NbTriangles()+1):
                ids=np.array(tri.Triangle(i).Get())-1+start
                triangles.append(ids[::-1] if rec['reversed'] else ids)
        e.Next()
    mesh=trimesh.Trimesh(vertices=vertices,faces=triangles,process=True)
    return props,faces,mesh

def holes(faces):
    """Merge split cylindrical faces by axis/radius, rejecting fillet arcs.

Depth is the axial extent of the cylindrical section, not an assumed thread.
Planar hex pockets remain in the complete face inventory.
"""
    groups={}
    for f in faces:
        if f['surface']!='GeomAbs_Cylinder' or not f['reversed']: continue
        if f['uv'][1]-f['uv'][0] < np.pi-.00001: continue
        axis=np.array(f['axis']); loc=np.array(f['location_mm'])
        end=np.array([loc+axis*v for v in f['uv'][2:]])
        if axis[np.argmax(abs(axis))]<0: axis=-axis
        foot=loc-axis*(loc@axis)
        key=tuple(np.round(np.r_[axis,foot,f['radius_mm']],5))
        if key not in groups:
            groups[key]=dict(diameter_mm=2*f['radius_mm'],axis=axis,axis_point_mm=foot,face_ids=[],interval_mm=[np.inf,-np.inf],surface_intervals_mm=[],angular_span_rad=0.)
        g=groups[key];g['face_ids'].append(f['id']);s=end@axis
        g['surface_intervals_mm'].append(sorted(s.tolist()))
        g['interval_mm']=[min(g['interval_mm'][0],min(s)),max(g['interval_mm'][1],max(s))]
        g['angular_span_rad']+=f['uv'][1]-f['uv'][0]
    result=[]
    for g in groups.values():
        intervals=[]
        for a,b in sorted(g['surface_intervals_mm']):
            if intervals and a<=intervals[-1][1]+1e-5:intervals[-1][1]=max(b,intervals[-1][1])
            else:intervals.append([a,b])
        g['axial_material_intervals_mm']=intervals
        g['cylindrical_material_depth_mm']=sum(b-a for a,b in intervals)
        g['partial_cylinder']=g['angular_span_rad']<2*np.pi-1e-5
        g['depth_mm']=g['interval_mm'][1]-g['interval_mm'][0]
        g['endpoints_mm']=np.array(g['axis_point_mm'])+np.array(g['interval_mm'])[:,None]*g['axis']
        g['id']=f'H{len(result)+1:02d}'; result.append(g)
    return result

def mass_properties(p,T,density,override):
    mass=p['volume_mm3']*density*1e-6 if override is None else float(override)
    if not np.isfinite(mass) or mass<=0: raise ValueError('Mass must be positive')
    I=p['volume_inertia_com_mm5']*(mass/p['volume_mm3'])*1e-6
    return dict(mass_kg=mass,com_m=apply(T,p['com_native_mm']*.001),
                inertia_com_kg_m2=T[:3,:3]@I@T[:3,:3].T,
                density_g_cm3=density,mass_source='homogeneous CAD estimate' if override is None else 'measured override')

def candidates(clamp_faces, clamp_holes, holder_faces, holder_holes, T_wc):
    # The four source axes and their mating plane come from B-Rep surfaces.
    # Fail explicitly if a replacement CAD no longer has this mounting interface.
    fixing=sorted([h for h in holder_holes if abs(h['diameter_mm']-3.4)<1e-6],
                  key=lambda h:tuple(np.round(h['axis_point_mm'][[0,2]],5)))
    assert len(fixing)==4
    mounting=[f for f in holder_faces if f['surface']=='GeomAbs_Plane'
              and f['area_mm2']>700 and np.linalg.norm(f['normal']-[0,-1,0])<1e-8
              and abs(f['location_mm'][1])<1e-8]
    assert len(mounting)==1
    plane=mounting[0]
    source=[]
    for hole in fixing:
        axis=np.asarray(hole['axis']);point=np.asarray(hole['axis_point_mm'])
        normal=np.asarray(plane['normal'])
        assert abs(axis@normal)>1-1e-10
        source.append(point+axis*((np.asarray(plane['location_mm'])-point)@normal)/(axis@normal))
    source=np.array(source)
    panels=[f for f in clamp_faces if f['surface']=='GeomAbs_Plane' and f['area_mm2']>1200 and abs(f['normal'][1])>.99]
    results=[]
    for panel in panels:
        n=np.array(panel['normal']); side='positive_y' if n[1]>0 else 'negative_y'
        group=[h for h in clamp_holes if abs(h['depth_mm']-1.3)<1e-5 and
               abs(h['diameter_mm']-3.6)<1e-5 and abs((h['endpoints_mm'][0]-panel['location_mm'])@n)<1.31]
        group=sorted(group,key=lambda h:h['endpoints_mm'].mean(0)[2])
        assert len(group)==8
        # A 2 x 4 array: 8 mm across wrist X, 10 mm along wrist Z.
        layers=[group[i:i+2] for i in range(0,8,2)]
        for row in range(3):
            chosen=layers[row]+layers[row+1]
            endpoints=np.array([h['endpoints_mm'].mean(0) for h in chosen])
            # Project measured axes to the mating plane.
            points=endpoints-(endpoints-panel['location_mm'])@n[:,None]*n
            center=points.mean(0)
            z=(points[2:].mean(0)-points[:2].mean(0));z/=np.linalg.norm(z)
            for sign in (-1,1):
                u=sign*z;R=np.column_stack((u,n,np.cross(u,n)))
                T=np.eye(4);T[:3,:3]=R;T[:3,3]=center*.001
                matched=apply(T,source*.001)*1000
                distances=np.linalg.norm(matched[:,None]-points[None,:],axis=2)
                correspondence=distances.argmin(axis=1)
                residual=distances.min(axis=1)
                direction='rear' if R[0,2]<0 else 'front'
                key=f'{side}_{direction}_{("lower","center","upper")[row]}'
                results.append(dict(id=key,T_clamp_holder=T,T_wrist_holder=T_wc@T,
                    clamp_hole_ids=[h['id'] for h in chosen],clamp_hole_centers_native_mm=points,
                    screw_pairs=[dict(id=f'S{i+1}',clamp_hole_id=chosen[j]['id'],holder_center_mm=source[i],
                        clamp_center_mm=points[j],center_wrist_m=apply(T_wc,points[j]*.001),
                        axis_wrist=T_wc[:3,:3]@n,residual_mm=residual[i]) for i,j in enumerate(correspondence)],
                    holder_hole_centers_native_mm=source,coaxial_residual_mm=residual,
                    plane_residual_mm=float(abs((center-panel['location_mm'])@n)),
                    clamp_diameter_mm=3.6,holder_diameter_mm=3.4,pattern_mm=[10,8]))
    return results

def clearance_bound(bounds_a, bounds_b):
    """Euclidean AABB separation, a lower bound for the original mesh surfaces."""
    a, b = np.asarray(bounds_a), np.asarray(bounds_b)
    axis_gaps = np.maximum(np.maximum(a[0] - b[1], b[0] - a[1]), 0)
    return float(np.linalg.norm(axis_gaps) * 1000)


def main():
    mount = load_config(DEFAULT_CONFIG)
    cfg = mount['bracket']
    props={}; faces={}; meshes={}; hs={}
    for name,filename in FILES.items():
        path=BRACKET/filename
        assert hashlib.sha256(path.read_bytes()).hexdigest()==HASHES[name], 'Original STEP bytes changed'
        deflection = (.04, .12) if name == 'wrist_clamp' else (.09, .22)
        props[name],faces[name],meshes[name]=extract(read_step(path), *deflection)
        hs[name]=holes(faces[name])
    zero=URDFTree(H2).poses('pelvis')[0]['right_wrist_yaw_link']
    Twc=np.linalg.inv(zero)
    choices=candidates(faces['wrist_clamp'],hs['wrist_clamp'],faces['marker_holder'],hs['marker_holder'],Twc)
    fixing=[h for h in hs['marker_holder'] if abs(h['diameter_mm']-3.4)<1e-6]
    for candidate in choices:
        for pair in candidate['screw_pairs']:
            hole=min(fixing,key=lambda h:np.linalg.norm(np.array(h['axis_point_mm'])-pair['holder_center_mm']))
            pair['holder_hole_id']=hole['id']
    choice=next(x for x in choices if x['id']==cfg['selected_mount'])
    Twh=choice['T_wrist_holder']
    if not choice['id'].startswith('negative_y_') or max(choice['coaxial_residual_mm']) >= .001:
        raise ValueError('四球支架须装在手背侧，孔轴残差须小于 0.001 mm')
    # Verify the exported whole-robot datum with independent matching mesh vertices.
    wrist=trimesh.load(H2.parent/'meshes/right_wrist_yaw_link.stl')
    cm=meshes['wrist_clamp'].copy();cm.vertices=apply(Twc,cm.vertices*.001)
    d,ids=cKDTree(wrist.vertices).query(cm.vertices);mask=d<1e-6
    assert mask.sum()>100
    fit,_,cost=trimesh.registration.procrustes(cm.vertices[mask],wrist.vertices[ids[mask]],scale=False,reflection=False)
    # Dense surface centroids and vertices against original triangular shell.
    points=np.vstack([cm.vertices,cm.triangles_center]);near,dist,idx=wrist.nearest.on_surface(points)
    signed=np.sum((points-near)*wrist.face_normals[idx],axis=1)
    mating=dist<.00015
    alignment=dict(native_frame='H2 pelvis at all joints zero; verified by shared mesh vertices',
        matching_vertices=int(mask.sum()),matching_vertex_max_mm=float(d[mask].max()*1000),
        fitted_correction=fit,registration_rms_mm=float(np.sqrt(cost)*1000),
        cavity_near_samples=int(mating.sum()),cavity_distance_percentiles_mm=np.percentile(dist[mating]*1000,[0,50,95,100]),
        max_sampled_penetration_mm=float(max(0,-min(signed))*1000),
        note='夹具内壁与官方手腕 STL 局部贴配，数值受三角化精度影响。')
    records={}
    for name,T in [('wrist_clamp',Twc),('marker_holder',Twh)]:
        mesh=meshes[name].copy();mesh.vertices=apply(T,mesh.vertices*.001)
        records[name]={**props[name],**mass_properties(props[name],T,cfg['material_density_g_cm3'],cfg['measured_mass_kg'][name]),
            'bounds_wrist_m':mesh.bounds,'dimensions_native_mm':np.ptp(props[name]['bounds_native_mm'],axis=0),
            'mesh_triangles':len(mesh.faces),'mesh_file':name+'.stl',
            'sha256':HASHES[name],'holes':hs[name]}
        meshes[name]=mesh
    # Four split Ø2.4 cylindrical bores terminate at the actual planar seat tops.
    seats=sorted([h for h in hs['marker_holder'] if abs(h['diameter_mm']-2.4)<1e-6],key=lambda h:tuple(np.round(h['axis_point_mm'][[0,2]],5)))
    assert len(seats)==4
    seat_points=np.array([h['endpoints_mm'][np.argmax(h['endpoints_mm'][:,1])] for h in seats])
    axes=np.tile([0.,1.,0.],(4,1))
    diameter=float(cfg['marker_diameter_mm']);height=float(cfg['marker_base_height_mm'])+diameter/2+float(cfg['marker_center_correction_mm'])
    if not np.isfinite([diameter,height,cfg['marker_mass_kg']]).all() or min(diameter,height,cfg['marker_mass_kg'])<=0: raise ValueError('Invalid marker dimensions/mass')
    centers=apply(Twh,(seat_points+axes*height)*.001);centroid=centers.mean(0)
    edges={f'M{i+1}-M{j+1}':float(np.linalg.norm(centers[i]-centers[j])*1000) for i,j in itertools.combinations(range(4),2)}
    sv=np.linalg.svd(centers-centroid,compute_uv=False)
    assert sv[-1]>.001
    if np.any(centers[:, 1] >= 0):
        raise ValueError('四颗反光球均须位于手腕 -Y 侧')
    marker_records={f'M{i+1}':dict(seat_holder_mm=s,axis_holder=a,center_wrist_m=c,rb_m=c-centroid,
        diameter_mm=diameter,mass_kg=cfg['marker_mass_kg']) for i,(s,a,c) in enumerate(zip(seat_points,axes,centers))}

    hand = URDFTree(WUJI)
    hand_poses = hand.poses('r_mount')[0]
    hand_mount = mount_pose(mount)
    cut = neck_data()
    face_center = apply(hand_mount, [0, 0, cut['cut_z_mm'] / 1000])
    face_offset_mm = (face_center - cut['h2_face_center_wrist_m']) * 1000
    if np.max(abs(face_offset_mm)) > .001 or not np.allclose(hand_mount[:3, 2], [-1, 0, 0], atol=1e-9):
        raise ValueError(f'颈段截面与 H2 腕端面未对齐：{face_offset_mm} mm')
    hand_vertices = []
    for name, pose in hand_poses.items():
        visual = hand.links[name].find('visual')
        mesh = None if visual is None else visual.find('geometry/mesh')
        if mesh is None:
            continue
        if name == 'r_mount':
            path = ASSEMBLED / cut['neck']['mesh_file']
        else:
            path = WUJI.parent.parent/'vendor/meshes/right'/Path(mesh.get('filename')).name
        if not path.exists():
            raise FileNotFoundError(f'{path}。请先运行 scripts/tools/fetch_wuji_hand2.py')
        vertices = apply(hand_mount @ pose @ origin(visual.find('origin')), trimesh.load(path).vertices)
        if name == 'r_mount':
            neck_bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
        else:
            hand_vertices.append(vertices)
    vertices = np.vstack(hand_vertices)
    hand_bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
    direct_gap_mm = (neck_bounds[0, 0] - wrist.bounds[1, 0]) * 1000
    if abs(direct_gap_mm) > .001:
        raise ValueError(f'直装端面的轴向差为 {direct_gap_mm:.4f} mm')
    # Both side exits in the tessellated neck, plus an outward allowance.
    # This covers the plug next to the green seal; the free cable beyond it
    # has no STEP geometry and must be dressed on the robot.
    exits = []
    for sign in (-1, 1):
        corners = np.array(list(itertools.product([16 * sign, 36 * sign], [-4.55, 4.55],
                                                  [-16, cut['cut_z_mm']])))
        points = apply(hand_mount, corners * .001)
        exits.append(np.array([points.min(axis=0), points.max(axis=0)]))
    checks = {
        'direct_mount_axial_gap_mm': max(0., direct_gap_mm),
        'clamp_to_hand_mm': clearance_bound(meshes['wrist_clamp'].bounds, hand_bounds),
        'holder_to_hand_mm': clearance_bound(meshes['marker_holder'].bounds, hand_bounds),
        'holder_to_neck_mm': clearance_bound(meshes['marker_holder'].bounds, neck_bounds),
        'holder_to_cable_exits_mm': min(clearance_bound(meshes['marker_holder'].bounds, box) for box in exits),
        'clamp_to_neck_mm': clearance_bound(meshes['wrist_clamp'].bounds, neck_bounds),
        'holder_to_wrist_mm': clearance_bound(meshes['marker_holder'].bounds, wrist.bounds),
        'markers_to_hand_mm': min(clearance_bound([c-diameter/2000, c+diameter/2000], hand_bounds) for c in centers),
        'markers_to_neck_mm': min(clearance_bound([c-diameter/2000, c+diameter/2000], neck_bounds) for c in centers),
        'markers_to_wrist_mm': min(clearance_bound([c-diameter/2000, c+diameter/2000], wrist.bounds) for c in centers),
    }
    if min(value for key, value in checks.items() if key != 'direct_mount_axial_gap_mm') <= 0:
        raise ValueError('装配包围盒未能证明支架和球与手腕、灵巧手的净空')
    # Exact solid/solid check in native clamp coordinates, independent of tessellation.
    transform=choice['T_clamp_holder'].copy();transform[:3,3]*=1000
    tr=gp_Trsf();tr.SetValues(*transform[:3].ravel().tolist())
    clamp_shape=read_step(BRACKET/FILES['wrist_clamp'])
    holder_shape=BRepBuilderAPI_Transform(read_step(BRACKET/FILES['marker_holder']),tr,True).Shape()
    common=BRepAlgoAPI_Common(clamp_shape,holder_shape);common.Build()
    volume=GProp_GProps();BRepGProp.VolumeProperties_s(common.Shape(),volume)
    distance=BRepExtrema_DistShapeShape(clamp_shape,holder_shape);distance.Perform()
    mating_check=dict(common_volume_mm3=volume.Mass(),surface_distance_mm=distance.Value())
    if mating_check['common_volume_mm3'] > 1e-6 or mating_check['surface_distance_mm'] > .001:
        raise ValueError(f'支架与夹具的贴合异常：{mating_check}')
    report=dict(schema_version=3,brep_mating_check=mating_check,T_wrist_neck=hand_mount,
        neck_cut_face_center_wrist_m=face_center, neck_cut_face_offset_mm=face_offset_mm,
        T_wrist_r_wrist=hand_mount @ hand_poses['r_wrist'],
        T_wrist_clamp=Twc,T_clamp_holder=choice['T_clamp_holder'],
        T_wrist_holder=Twh,selected_mount=choice['id'],parts=records,candidates=choices,
        wrist_registration=alignment,clearance_lower_bounds_mm=checks,cable_exit_proxy_bounds_wrist_m=exits,
        markers=marker_records,pair_distances_mm=edges,
        marker_seat_to_center_mm=height,marker_diameter_mm=diameter,bracket_parameters=cfg)
    for name, mesh in meshes.items():
        mesh.export(BRACKET / records[name]['mesh_file'])
    save(BRACKET/'assembly.json',report)

    offset = dict(T_tcp_rb=dict(xyz_m=centroid.tolist(),quat_xyzw=[0,0,0,1]),
                  marker_geometry={name: {key: [round(float(x), 12) for x in marker[key]]
                                          for key in ('center_wrist_m', 'rb_m')}
                                   for name, marker in marker_records.items()})
    prefix = DEFAULT_CONFIG.read_text().split(GENERATED, 1)[0]
    DEFAULT_CONFIG.write_text(prefix + GENERATED + '\n' + yaml.safe_dump(
        offset, sort_keys=False, default_flow_style=None, width=120))
    print(json.dumps(dict(selected_mount=choice['id'], max_hole_offset_mm=max(choice['coaxial_residual_mm']),
        fixture_clearance_lower_bounds_mm=checks, centers_wrist_m=centers),indent=2,default=serial))

if __name__=='__main__': main()
