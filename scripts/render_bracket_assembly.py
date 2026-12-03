#!/usr/bin/env python3
"""Chinese assembly sheets from the original meshes and exact STEP tessellations."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle
import trimesh
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from render_h2_wuji2_assembly import meshes,view2d,BG,INK


def setup():
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11,'text.color':INK})


def draw(ax,parts,projection=np.eye(3),limits=None):
    p=[(n,t@projection.T,c) for n,t,c in parts]
    if limits is None:
        v=np.concatenate([t.reshape(-1,3) for _,t,_ in p]);lo=v.min(0);hi=v.max(0)
        limits=((lo[0]-15,hi[0]+15),(lo[1]-20,hi[1]+20))
    view2d(ax,p,[0,1],2,limits)
    ax.set_xlabel('');ax.set_ylabel('');ax.set_axis_off()


def point_labels(ax,centers,P,offsets):
    for i,(c,offset) in enumerate(zip(centers,offsets),1):
        p=P@c
        ax.annotate(f'M{i}',p[:2],xytext=offset,textcoords='offset points',ha='center',va='center',fontsize=12,fontweight='bold',
            color='#3b6600',bbox=dict(boxstyle='round,pad=.25',facecolor='white',edgecolor='#a5bb74',alpha=.95),
            arrowprops=dict(arrowstyle='-',color='#578015',lw=1.3),zorder=30)


def footer(fig,text): fig.text(.045,.035,text,fontsize=10,color='#586979',linespacing=1.7,va='bottom')

def render():
    setup();parts,T,poses,cfg=meshes()
    data=json.loads((ROOT/'assets/bracket_cad/assembly.json').read_text())
    for name,color in [('wrist_clamp',[.16,.43,.61]),('marker_holder',[.94,.46,.17])]:
        tri=trimesh.load(ROOT/data['parts'][name]['mesh_path']).triangles*1000
        parts.append((name,tri,np.array(color)))
    centers=np.array([m['center_wrist_m'] for m in data['markers'].values()])*1000
    for i,p in enumerate(centers):
        ball=trimesh.creation.icosphere(subdivisions=3,radius=data['assumptions']['marker_diameter_mm']/2)
        parts.append((f'M{i+1}',ball.triangles+p,np.array([.78,.96,.28])))
    front=np.array([[1,0,0],[0,0,1],[0,-1,0]])
    side=np.eye(3)
    view=np.array([.30,.85,.43]);view/=np.linalg.norm(view)
    horizontal=np.cross([0,0,1],view);horizontal/=np.linalg.norm(horizontal)
    # +X/fingers should point right in the oblique panel.
    horizontal=-horizontal
    vertical=np.cross(view,horizontal)
    if vertical[2]<0:vertical=-vertical
    iso=np.array([horizontal,vertical,view])
    fig=plt.figure(figsize=(18,12),facecolor=BG)
    fig.text(.045,.95,'H2 × Wuji Hand 2.2｜实机直装',fontsize=26,fontweight='bold')
    fig.text(.045,.905,'银白手腕 · 蓝色夹具 · 橙色四球支架 · 黑色手底座 · 绿色反光球',fontsize=13,color='#586979')
    gs=fig.add_gridspec(2,2,left=.04,right=.96,bottom=.14,top=.85,wspace=.16,hspace=.3)
    ax=fig.add_subplot(gs[0,0]);draw(ax,parts,front);ax.set_title('01  手背正视｜手指沿手腕 +X',loc='left',pad=12,fontweight='bold')
    ax=fig.add_subplot(gs[0,1]);draw(ax,parts,side);ax.set_title('02  侧视｜底座直接靠近腕端',loc='left',pad=12,fontweight='bold')
    ax=fig.add_subplot(gs[1,0]);draw(ax,parts,front,((15,115),(-60,60)));ax.set_title('03  直装接口放大｜外部加长量 0 mm',loc='left',pad=12,fontweight='bold')
    x=T[0,3]*1000
    ax.axvline(x,color='#24847b',ls='--',lw=1)
    ax.annotate('r_mount 轴向基准\nX = 54.533 mm',xy=(x,-22),xytext=(83,-52),ha='center',fontsize=10,color='#146c66',arrowprops=dict(arrowstyle='->',color='#146c66'),bbox=dict(fc='white',ec='none',pad=2))
    ax=fig.add_subplot(gs[1,1]);ax.axis('off')
    lines=[('安装方向','rpy = [0, −π/2, 0]，与实拍一致'),('手腕 → r_mount（m）','[0.054532677, 0, −0.000172210]'),('手与夹具 / 支架最小采样间距',f"{data['hand_clearance']['wrist_clamp']['sampled_hand_min_gap_mm']:.3f} / {data['hand_clearance']['marker_holder']['sampled_hand_min_gap_mm']:.3f} mm"),('直装基准的精度边界','官方 STL 未解析实物端面凹槽；嵌入深度仍需实测')]
    for i,(label,value) in enumerate(lines):
        y=.95-i*.235;ax.text(.02,y,label,fontsize=12,fontweight='bold',va='top');ax.text(.02,y-.09,value,fontsize=11,color='#52667c',va='top')
    footer(fig,'直装名义值采用官方手腕网格前端包络，移除原 5 mm 暂估外部转接量。\n原始 STEP 保持不变；夹具内腔存在约 0.10 mm 局部设计干涉，装配与打印公差需现场核验。')
    fig.savefig(ROOT/'docs/images/h2_wuji_hand2_assembly.png',dpi=230,facecolor=BG);plt.close(fig)

    fig=plt.figure(figsize=(21,15),facecolor=BG)
    fig.text(.045,.95,'H2 手腕夹具与四球支架｜机械装配图',fontsize=27,fontweight='bold')
    fig.text(.045,.91,'默认：+Y 侧 · 朝手腕后方 · 下排四孔｜12 组候选已比较，完整位姿与孔表见 assets/bracket_cad/assembly.json',fontsize=12,color='#586979')
    gs=fig.add_gridspec(2,6,left=.04,right=.97,bottom=.16,top=.85,wspace=.35,hspace=.36,height_ratios=[1,1.05])
    for k,(P,title) in enumerate([(np.array([[1,0,0],[0,0,1],[0,1,0]]),'01  正面 X–Z（支架侧）'),(side,'02  侧面 X–Y'),(iso,'03  立体总成')]):
        ax=fig.add_subplot(gs[0,2*k:2*k+2]);draw(ax,parts,P)
        ax.set_title(title,loc='left',fontweight='bold',pad=15)
        if k==1: offsets=[(-30,-20),(-25,20),(30,-15),(30,20)]
        else: offsets=[(12,-22),(-23,-18),(-12,23),(25,10)]
        point_labels(ax,centers,P,offsets)
    ax=fig.add_subplot(gs[1,:3]);ax.set_title('04  螺丝孔局部展开｜两接合面沿法向分开展示',loc='left',fontweight='bold',pad=18)
    # Plot the two real mating patterns in holder X/Z coordinates, at identical scale.
    points=np.array([[-5,-4],[-5,4],[5,-4],[5,4]])
    for shift,diam,color,name in [(-17,3.4,'#d17525','支架底面 Y=0\nØ3.4 通孔 / Ø6 头部避让'),(17,3.6,'#29769e','夹具 +Y 下排面\nØ3.6 圆孔段深 1.3 mm')]:
        ax.add_patch(plt.Rectangle((shift-10,-9),20,18,facecolor=color,alpha=.12,edgecolor=color,lw=1.5))
        for i,(x,z) in enumerate(points,1):
            ax.add_patch(Circle((x+shift,z),diam/2,facecolor='white',edgecolor=color,lw=2))
            if shift<0:ax.add_patch(Circle((x+shift,z),3,fill=False,edgecolor=color,ls=':',lw=1))
            ax.text(x+shift,z+3.5,f'S{i}',color=color,ha='center',fontsize=10,fontweight='bold')
        ax.text(shift,-12,name,ha='center',va='top',fontsize=10,color=color)
    for x,z in points:
        ax.annotate('',xy=(x+17-2,z),xytext=(x-17+2,z),arrowprops=dict(arrowstyle='->',ls='--',color='#a6b0bb',lw=.8))
    ax.annotate('',xy=(-22,10),xytext=(-12,10),arrowprops=dict(arrowstyle='<->',color=INK));ax.text(-17,11,'10 mm',ha='center',fontsize=10)
    ax.annotate('',xy=(-29,-4),xytext=(-29,4),arrowprops=dict(arrowstyle='<->',color=INK));ax.text(-32,0,'8 mm',rotation=90,ha='center',va='center',fontsize=10)
    ax.set(xlim=(-36,33),ylim=(-21,16),aspect='equal');ax.axis('off')
    ax.text(-34,-19,'S1–S4 对应同轴拧入；M3 通孔装配，紧固件长度/螺母按实物核验。',fontsize=10)
    ax=fig.add_subplot(gs[1,3:]);ax.axis('off');ax.set_title('05  球心坐标与刚体几何｜手腕局部坐标系',loc='left',fontweight='bold',pad=18)
    rows=[[f'M{i+1}',*[f'{v:.8f}' for v in p*.001]] for i,p in enumerate(centers)]
    tab=ax.table(cellText=rows,colLabels=['球号','X（m）','Y（m）','Z（m）'],loc='upper center',cellLoc='center',bbox=[0,.48,1,.43]);tab.auto_set_font_size(False);tab.set_fontsize(10)
    for (r,c),cell in tab.get_celld().items():cell.set_edgecolor('#d5dee6');cell.set_facecolor('#e7eef5' if r==0 else 'white')
    e=list(data['pair_distances_mm'].items())
    for k in range(2):ax.text(.02,.37-k*.09,'    '.join(f'{name}: {val:.3f}' for name,val in e[k*3:k*3+3])+' mm',fontsize=10)
    ax.text(.02,.13,f"默认球径 {data['assumptions']['marker_diameter_mm']:g} mm；球心 = 座顶 + {data['marker_seat_to_center_mm']:g} mm × 座轴\n四球非共面；以质心为 RB 原点，轴向保持与手腕一致。",fontsize=11,linespacing=1.8,va='top')
    footer(fig,'球座为 Ø2.4 mm 通孔＋Ø4.3 mm 背面沉孔；不是 M3/M4 螺纹。默认球径/座高仅为可配置名义值，OptiTrack 球需适配与实测。\n夹具 45.01 g + 支架 13.90 g（均匀密度 1.24 g/cm³）；四孔最大同轴残差 < 0.0001 mm；线缆未建模，需核验走线。')
    fig.savefig(ROOT/'docs/images/wrist_clamp_and_markers_assembly.png',dpi=230,facecolor=BG);plt.close(fig)
    print('Rendered both assembly sheets',flush=True)

if __name__=='__main__':render()
