#!/usr/bin/env python3
"""Reproduce exact STEP B-Rep properties, mating candidates, tessellation and RB.

Only this CAD tool needs OCP/trimesh; normal control/analysis stays numpy/scipy.
Frames: T_A_B maps B coordinates into A. STEP millimetres -> robot metres.
"""
from pathlib import Path
import hashlib
import json
import sys
import itertools
import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from h2_accuracy.urdf_dynamics import URDFTree
FILES = {'wrist_clamp': 'right_wrist_yaw_link_01_clamp.STEP',
         'marker_holder': 'laser_ball_acctachment.STEP'}
HASHES = {'wrist_clamp':'d8ebd646f04805af8a79f7df02a3a1e7ef84a1d83b8a79d1cbe2aa6cc7d741ac',
          'marker_holder':'ee71a3f9fba123bc1cf8fc46d654baa5c807069ca48f27910b06091f7f8a1164'}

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

def extract(shape):
    g=GProp_GProps(); BRepGProp.VolumeProperties_s(shape,g)
    I=g.MatrixOfInertia()
    box=Bnd_Box(); BRepBndLib.AddOptimal_s(shape,box,False,False)
    e=TopExp_Explorer(shape,TopAbs_SOLID); count=0
    while e.More(): count+=1; e.Next()
    props=dict(volume_mm3=g.Mass(),com_native_mm=coord(g.CentreOfMass()),
               volume_inertia_com_mm5=np.array([[I.Value(i,j) for j in range(1,4)] for i in range(1,4)]),
               bounds_native_mm=np.array([coord(box.CornerMin()),coord(box.CornerMax())]),solid_count=count)
    faces=[]; vertices=[]; triangles=[]
    BRepMesh_IncrementalMesh(shape,.04,False,.12,True)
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

def main():
    cfg=yaml.safe_load((ROOT/'config/bracket_mount.yaml').read_text()); dest=ROOT/'assets/bracket_cad/generated';dest.mkdir(exist_ok=True)
    props={}; faces={}; meshes={}; hs={}
    for name,filename in FILES.items():
        path=ROOT/'assets/bracket_cad'/filename
        assert hashlib.sha256(path.read_bytes()).hexdigest()==HASHES[name], 'Original STEP bytes changed'
        props[name],faces[name],meshes[name]=extract(read_step(path));hs[name]=holes(faces[name])
    zero=URDFTree(ROOT/'assets/h2_official/H2.urdf').poses('pelvis')[0]['right_wrist_yaw_link']
    Twc=np.linalg.inv(zero)
    choices=candidates(faces['wrist_clamp'],hs['wrist_clamp'],faces['marker_holder'],hs['marker_holder'],Twc)
    fixing=[h for h in hs['marker_holder'] if abs(h['diameter_mm']-3.4)<1e-6]
    for candidate in choices:
        for pair in candidate['screw_pairs']:
            hole=min(fixing,key=lambda h:np.linalg.norm(np.array(h['axis_point_mm'])-pair['holder_center_mm']))
            pair['holder_hole_id']=hole['id']
    choice=next(x for x in choices if x['id']==cfg['selected_mount']);Twh=choice['T_wrist_holder']
    # Verify the exported whole-robot datum with independent matching mesh vertices.
    wrist=trimesh.load(ROOT/'assets/h2_official/meshes/right_wrist_yaw_link.stl')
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
        note='About 0.10 mm local designed interference is present; not mathematically zero penetration. Official shell is STL, so distances are tessellation-limited.')
    records={}
    for name,T in [('wrist_clamp',Twc),('marker_holder',Twh)]:
        mesh=meshes[name].copy();mesh.vertices=apply(T,mesh.vertices*.001)
        mesh.export(dest/(name+'.stl'))
        records[name]={**props[name],**mass_properties(props[name],T,cfg['material_density_g_cm3'],cfg['measured_mass_kg'][name]),
            'bounds_wrist_m':mesh.bounds,'dimensions_native_mm':np.ptp(props[name]['bounds_native_mm'],axis=0),
            'mesh_triangles':len(mesh.faces),'mesh_path':str((dest/(name+'.stl')).relative_to(ROOT)),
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
    marker_records={f'M{i+1}':dict(seat_holder_mm=s,axis_holder=a,center_wrist_m=c,rb_m=c-centroid,
        cad_m=c,diameter_mm=diameter,mass_kg=cfg['marker_mass_kg']) for i,(s,a,c) in enumerate(zip(seat_points,axes,centers))}
    offset=dict(tcp_link='right_wrist_yaw_link',T_tcp_rb=dict(xyz_m=centroid.tolist(),quat_xyzw=[0,0,0,1]),
        provenance='Exact STEP seats; nominal, unmeasured sphere height. Not a measured Motive calibration.',
        marker_diameter_mm=diameter,seat_to_center_mm=height,marker_geometry=marker_records,pair_distances_mm=edges,
        centered_singular_values_m=sv,configuration='config/bracket_mount.yaml')
    # JSON normalization handles numpy without YAML-specific binary tags.
    offset=json.loads(json.dumps(offset,default=serial))
    (ROOT/'config/tcp_marker_offset_wuji2.yaml').write_text(yaml.safe_dump(offset,sort_keys=False,allow_unicode=True))
    # Mesh/mesh nearest clearance checks, including direct mounted palm base.
    mountcfg=yaml.safe_load((ROOT/'config/wuji_hand2_mount.yaml').read_text());Tm=np.eye(4)
    Tm[:3,:3]=Rotation.from_euler('xyz',mountcfg['rpy_rad']).as_matrix()
    Tm[:3,3]=np.array(mountcfg['flange_offset_m'])+mountcfg['adapter_thickness_m']*np.array(mountcfg['adapter_axis_parent'])
    handtree=URDFTree(ROOT/'assets/wuji_hand2/source/right.urdf');hparts=[]
    for name,P in handtree.poses('r_mount')[0].items():
        path=ROOT/'assets/wuji_hand2/vendor/meshes/right'/f'{name}.STL'
        if path.exists():
            m=trimesh.load(path);m.apply_transform(Tm@P);hparts.append(m)
    hand=trimesh.util.concatenate(hparts)
    checks={}
    for name,mesh in meshes.items():
        p=np.vstack([mesh.vertices,mesh.triangles_center]);near,dist,idx=hand.nearest.on_surface(p)
        signed=np.sum((p-near)*hand.face_normals[idx],axis=1)
        checks[name]=dict(sampled_hand_min_gap_mm=float(min(dist)*1000),max_sampled_hand_penetration_mm=float(max(0,-min(signed))*1000))
    np.savez_compressed(ROOT/'assets/bracket_cad/optical_surfaces.npz', **{name:mesh.triangles.astype(np.float32) for name,mesh in meshes.items()})
    # Exact solid/solid check in native clamp coordinates, independent of tessellation.
    transform=choice['T_clamp_holder'].copy();transform[:3,3]*=1000
    tr=gp_Trsf();tr.SetValues(*transform[:3].ravel().tolist())
    clamp_shape=read_step(ROOT/'assets/bracket_cad'/FILES['wrist_clamp'])
    holder_shape=BRepBuilderAPI_Transform(read_step(ROOT/'assets/bracket_cad'/FILES['marker_holder']),tr,True).Shape()
    common=BRepAlgoAPI_Common(clamp_shape,holder_shape);common.Build()
    volume=GProp_GProps();BRepGProp.VolumeProperties_s(common.Shape(),volume)
    distance=BRepExtrema_DistShapeShape(clamp_shape,holder_shape);distance.Perform()
    mating_check=dict(common_volume_mm3=volume.Mass(),surface_distance_mm=distance.Value())
    # Global axial separation proves the hand base cannot penetrate the wrist mesh.
    checks['direct_mount']=dict(axial_separation_mm=float((hand.bounds[0,0]-wrist.bounds[1,0])*1000),
        method='Disjoint X intervals of all exact STL vertices (not only point sampling).',
        note='Forward-envelope tangent mount; physical recess depth is not resolved by OEM mesh.')
    report=dict(schema_version=1,brep_mating_check=mating_check,T_wrist_clamp=Twc,T_clamp_holder=choice['T_clamp_holder'],
        T_wrist_holder=Twh,selected_mount=choice['id'],parts=records,candidates=choices,
        wrist_registration=alignment,hand_clearance=checks,markers=marker_records,pair_distances_mm=edges,
        marker_seat_to_center_mm=height,assumptions=cfg)
    save(ROOT/'assets/bracket_cad/assembly.json',report)
    save(ROOT/'assets/bracket_cad/brep_inventory.json',faces)
    # Compact geometry used by system Python; all inertia tensors expressed in wrist axes.
    optical=yaml.safe_load((ROOT/'config/cameras_sim.yaml').read_text())
    optical['markers_m']=(centers-centroid).tolist();optical['marker_source']='tcp_marker_offset_wuji2.yaml; generated from STEP seats and configured sphere size'
    (ROOT/'config/cameras_sim.yaml').write_text('# Camera extrinsics are hypothetical, not calibrated on hardware.\n'+yaml.safe_dump(optical,sort_keys=False))
    print(json.dumps(dict(parts={k:{j:v[j] for j in ('dimensions_native_mm','mass_kg','volume_mm3','mesh_triangles')} for k,v in records.items()},alignment=alignment,selected_mount=choice['id'],centers_m=centers,edges_mm=edges,clearance=checks),indent=2,default=serial))

if __name__=='__main__': main()
