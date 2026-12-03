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
    parts.append(('H2 wrist',_triangles(wrist.read_bytes())*1000,np.array([.76,.80,.84])))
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
    from render_bracket_assembly import render
    render()


if __name__=='__main__':main()
