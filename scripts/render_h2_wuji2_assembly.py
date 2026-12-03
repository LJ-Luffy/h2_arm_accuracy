#!/usr/bin/env python3
"""Render orthographic engineering views from pinned, unmodified official STL."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from h2_accuracy.stl_utils import _triangles
from h2_accuracy.urdf_dynamics import URDFTree
from build_h2_wuji2_model import load_config,mount_pose,DEFAULT_CONFIG

BG='#f6f8fb';INK='#172b40';MUTED='#52667c'


def meshes():
    cfg=load_config(DEFAULT_CONFIG);T=mount_pose(cfg)
    tree=URDFTree(ROOT/'assets/wuji_hand2/source/right.urdf')
    poses=tree.poses('r_mount')[0];parts=[];raw=[]
    wrist=ROOT/'assets/h2_official/meshes/right_wrist_yaw_link.stl'
    parts.append(('H2 wrist',_triangles(wrist.read_bytes())*1000,np.array([.32,.47,.62])))
    for name,P in poses.items():
        file=ROOT/'assets/wuji_hand2/vendor/meshes/right'/(name+'.STL')
        link=tree.links[name]
        if link.find('visual') is None:continue
        tri=_triangles(file.read_bytes())
        p=tri@P[:3,:3].T+P[:3,3];raw.append(p.reshape(-1,3))
        v=p@T[:3,:3].T+T[:3,3]
        color=np.array([.90,.58,.20]) if 'thumb' in name else (np.array([.18,.23,.29]) if name in ('r_mount','r_wrist') else np.array([.64,.71,.77]))
        if 'sensor' in name:color=np.array([.16,.40,.41])
        parts.append((name,v*1000,color))
    vertices=np.concatenate(raw)
    result=dict(frame='r_mount',pose='20 joint angles zero, bare model with mount',
                min_m=vertices.min(axis=0).tolist(),max_m=vertices.max(axis=0).tolist(),
                size_m=np.ptp(vertices,axis=0).tolist(),mesh_units='metres',
                r_mount_attachment_plane='z=0; outward arm-side normal +Z',
                h2_wrist_mesh_max_x_m=float(parts[0][1][:,:,0].max()/1000))
    (ROOT/'assets/h2_wuji2/geometry_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return parts,T,poses,cfg


def shade(tri,base,light):
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);length=np.linalg.norm(n,axis=1)
    n/=np.maximum(length[:,None],1e-15)
    value=.50+.50*np.abs(n@np.asarray(light))
    return np.clip(base[None,:]*value[:,None],0,1)


def view2d(ax,parts,axes,depth,limits):
    triangles=[];colors=[];z=[]
    light=np.array([.3,.7,.6]);light/=np.linalg.norm(light)
    for name,tri,c in parts:
        triangles.append(tri[:,:,axes]);colors.append(shade(tri,c,light));z.append(tri[:,:,depth].mean(axis=1))
    triangles=np.concatenate(triangles);colors=np.concatenate(colors);order=np.argsort(np.concatenate(z))
    ax.add_collection(PolyCollection(triangles[order],facecolors=colors[order],edgecolors='none',rasterized=True))
    ax.set_xlim(*limits[0]);ax.set_ylim(*limits[1]);ax.set_aspect('equal');ax.set_facecolor(BG)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#b7c5d2')
    ax.tick_params(colors=MUTED,labelsize=8);ax.grid(alpha=.13);ax.set_axisbelow(True)
    ax.set_xlabel('Wrist X [mm]',color=MUTED,fontsize=9)
    ax.set_ylabel('Wrist '+('Z' if axes[1]==2 else 'Y')+' [mm]',color=MUTED,fontsize=9)


def label(ax,text,point,xytext,color=INK):
    ax.annotate(text,xy=point,xytext=xytext,color=color,fontsize=9,
                arrowprops=dict(arrowstyle='-',color=color,lw=.8),
                bbox=dict(boxstyle='round,pad=.3',fc=BG,ec='none',alpha=.95))


def triad(ax,O,R,axes,length=25,prefix=''):
    for i,(c,n) in enumerate(zip(('#d54b47','#279561','#4677cd'),'XYZ')):
        end=O+length*R[:,i]
        start=O[axes];stop=end[axes]
        if np.linalg.norm(stop-start)>1:
            ax.annotate('',xy=stop,xytext=start,arrowprops=dict(arrowstyle='->',color=c,lw=1.7))
            offset = np.array([0., -10. if prefix=='W:' else 7.]) if n in ('X','Z') else np.array([1.,2.])
            ax.text(*(stop+offset),prefix+n,fontsize=9,color=c,fontweight='bold')
        else:
            ax.scatter(*start,s=20,c=c,zorder=10)


def main():
    parts,T,poses,cfg=meshes();O=T[:3,3]*1000;R=T[:3,:3]
    fig=plt.figure(figsize=(16,10),facecolor=BG)
    fig.text(.05,.955,'H2 + WUJI HAND 2.2',fontsize=26,fontweight='bold',color=INK)
    fig.text(.05,.917,'ASSEMBLY CHECK  /  Official STL geometry  /  All finger joints at zero  /  Dimensions in mm',fontsize=11,color=MUTED)
    gs=fig.add_gridspec(2,2,left=.07,right=.96,bottom=.14,top=.86,wspace=.22,hspace=.44)
    ax=fig.add_subplot(gs[0,0]);view2d(ax,parts,[0,2],1,((-45,290),(-80,140)))
    ax.set_title('01  PALM VIEW  |  looking from +Y',loc='left',color=INK,fontweight='bold',fontsize=12,pad=12)
    triad(ax,np.zeros(3),np.eye(3),[0,2],30,'W:')
    triad(ax,O,R,[0,2],25,'M:')
    thumb=(R@poses['r_thumb_tip'][:3,3]+T[:3,3])*1000
    label(ax,'Thumb = mount +X = wrist +Z',thumb[[0,2]],[100,132],'#9b5a13')
    label(ax,'Fingers: wrist +X\n(mount -Z)',[245,0],[205,-62])
    label(ax,'r_mount / wuji_right_mount',O[[0,2]],[25,-68])
    palm=(T@poses['r_wrist']@np.array([*cfg['palm_tcp']['xyz_m'],1]))[:3]*1000
    ax.scatter(*palm[[0,2]],color='#1a9c9c',s=28,zorder=20)
    label(ax,'wuji_right_palm\n(chosen TCP)',palm[[0,2]],[-35,88],'#167f7d')
    ax=fig.add_subplot(gs[0,1]);view2d(ax,parts,[0,1],2,((-45,290),(-65,80)))
    ax.set_title('02  SIDE VIEW  |  looking from +Z (thumb side)',loc='left',color=INK,fontweight='bold',fontsize=12,pad=12)
    triad(ax,np.zeros(3),np.eye(3),[0,1],30,'W:')
    triad(ax,O,R,[0,1],25,'M:')
    label(ax,'Palm normal +Y\n(toward torso at H2 zero pose)',[140,12],[160,58],'#167f7d')
    ax.annotate('',xy=(140,52),xytext=(140,20),arrowprops=dict(arrowstyle='->',color='#167f7d',lw=2))
    label(ax,'right_wrist_yaw_link',[0,0],[-35,-57])
    ax=fig.add_subplot(gs[1,0])
    view=np.array([.3,-.9,.35]);view/=np.linalg.norm(view)
    horizontal=np.cross([0,0,1],view);horizontal/=np.linalg.norm(horizontal)
    vertical=np.cross(view,horizontal);projection=np.array([horizontal,vertical,view])
    projected=[(n,tri@projection.T,c) for n,tri,c in parts]
    points=np.concatenate([p.reshape(-1,3) for _,p,_ in projected]);lo=points.min(axis=0);hi=points.max(axis=0)
    view2d(ax,projected,[0,1],2,((lo[0]-20,hi[0]+20),(lo[1]-22,hi[1]+22)))
    ax.set_axis_off()
    ax.set_title('03  OBLIQUE VIEW  |  amber thumb',loc='left',color=INK,fontweight='bold',fontsize=12,pad=12)
    triad(ax,projection@O,projection@R,[0,1],25,'M:')
    ax=fig.add_subplot(gs[1,1]);view2d(ax,parts,[0,2],1,((20,115),(-46,46)))
    ax.set_title('04  WRIST INTERFACE  |  palm-side close-up',loc='left',color=INK,fontweight='bold',fontsize=12,pad=12)
    xmesh=parts[0][1][:,:,0].max();datum=cfg['flange_offset_m'][0]*1000
    for x,col in [(xmesh,'#6c8298'),(datum,'#ae7327'),(O[0],'#167f7d')]:
        ax.axvline(x,color=col,ls='--',lw=.8)
    ax.annotate('',xy=(datum,39),xytext=(O[0],39),arrowprops=dict(arrowstyle='<->',color='#ae7327',lw=1.2))
    label(ax,'5 mm assumed\nH2 adapter',[(datum+O[0])/2,39],[75,34],'#9b5a13')
    label(ax,'H2 mesh edge\nX = 54.533',[xmesh,-25],[22,-40])
    label(ax,'r_mount face\nZ_mount = 0',[O[0],-14],[78,-33],'#167f7d')
    ax.scatter(O[0],O[2],s=25,color='#167f7d',zorder=20)
    fig.text(.05,.075,'AXIS CONTRACT',fontsize=10,color=INK,fontweight='bold')
    fig.text(.17,.075,'Mount -Z → wrist +X (fingers)     Mount +Y → wrist +Y (palm)     Mount +X → wrist +Z (thumb)',fontsize=10,color=INK)
    fig.text(.05,.043,'H2 hand datum: X = 58.241 mm. Extra 5 mm adapter is provisional; verify stack-up, bolt pattern and adapter inertia on hardware.',fontsize=10,color='#9b5a13')
    dest=ROOT/'docs/images/h2_wuji_hand2_assembly.png';fig.savefig(dest,dpi=220,facecolor=BG);plt.close(fig)
    print(dest)


if __name__=='__main__':main()
