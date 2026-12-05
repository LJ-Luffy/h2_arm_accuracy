#!/usr/bin/env python3
"""从实机统计和采集配置重绘四张中文结论图。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from render_diagrams import BLUE, GREEN, GRID, INK, MUTED, RED, ROOT, card, setup_font, sheet

COLORS = (BLUE, "#b26830", GREEN)
POINT_STYLES = ("o", "s", "^")
IMAGE_NAMES = (
    "09_实机重复定位精度RP分析.png",
    "10_实机18点外参标定与残差.png",
    "11_实机绝对定位精度AP与点间距AD.png",
    "12_实机三阶段总览与误差拆解.png",
)


def panel(fig, rect, title, *, margins=(.047, .063, .018, .074), projection=None):
    card(fig, rect, title)
    x, y, w, h = rect
    l, b, r, t = margins
    ax = fig.add_axes([x+l, y+b, w-l-r, h-b-t], projection=projection)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, alpha=.65, axis="y", linewidth=.75)
    ax.tick_params(labelsize=10)
    return ax


def points_legend(fig, names, x=.96, y=.87):
    handles = [Line2D([], [], c=c, marker=m, label=f"{name} 点", lw=1.4, ms=4)
               for name,c,m in zip(names,COLORS,POINT_STYLES)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(x,y), ncol=len(handles),
               frameon=False, fontsize=10)


def bars(ax, names, columns, legends, colors=COLORS, *, annotate=False, decimals=2):
    x=np.arange(len(names))
    width=.78/len(columns)
    for i,(values,label,color) in enumerate(zip(columns,legends,colors)):
        rects=ax.bar(x+(i-(len(columns)-1)/2)*width,values,width*.91,color=color, label=label)
        if annotate:
            ax.bar_label(rects, fmt=f"%.{decimals}f", padding=3, fontsize=9)
    ax.set_xticks(x, names)
    if legends[0]:
        ax.legend(frameon=False, ncol=min(3,len(legends)), fontsize=9, loc="upper left")


def note(fig, text, x=.043, y=.046):
    fig.text(x,y,text,color=MUTED,fontsize=10.5,va="bottom")


def rp_plot(d, visits):
    rp=d["rp"]
    names=[r["point_id"] for r in rp["points"]]
    fig=sheet("实机重复定位精度 RP", "三点各 20 次，世界系四球原点为正式口径，到位后 2.0–3.0 s 取窗")
    points_legend(fig,names)
    for i,k in enumerate("xyz"):
        ax=panel(fig,(.042+.310*i,.493,.294,.322),f"世界 {k.upper()} 轴到位偏差")
        for name,c,m in zip(names,COLORS,POINT_STYLES):
            p=sorted((r for r in visits if r["point_id"]==name),key=lambda r:int(r["trial"]))
            ax.plot([int(r["trial"]) for r in p],[float(r[f"deviation_{k}_mm"]) for r in p],
                    c=c,marker=m,ms=3,lw=1.3)
        ax.axhline(0,c=MUTED,lw=.75)
        ax.set(xlim=(.5,20.5),xticks=[1,5,10,15,20],xlabel="轮次",ylabel="相对点均值（mm）")
    card(fig,(.042,.102,.324,.344),"同一工况的三种口径")
    rows=[("世界系刚体 RP", "rp_mm", BLUE),("世界系腕内 TCP RP","tcp_rp_mm","#b26830"),
          ("胸部系编码器 FK RP","fk_rp_mm",GREEN)]
    for i,(label,key,color) in enumerate(rows):
        worst=max(rp["points"],key=lambda r:r[key])
        y=.350-i*.090
        fig.text(.057,y,label,fontsize=11,color=MUTED,va="center")
        fig.text(.057,y-.036,f"{worst[key]:.3f} mm",weight="bold",fontsize=20,color=color,va="center")
        fig.text(.214,y-.037,f"{worst['point_id']} 点最大",fontsize=10.5,color=MUTED,va="center")
    ax=panel(fig,(.391,.102,.555,.344),"三测点 RP 对照",margins=(.061,.049,.024,.071))
    bars(ax,names,[[r[k] for r in rp["points"]] for _,k,_ in rows],
         ["刚体原点","腕内 TCP","编码器 FK"],annotate=True,decimals=3)
    ax.set_ylim(0,1.32*max(r["rp_mm"] for r in rp["points"]))
    ax.set_ylabel("重复定位精度（mm）")
    note(fig,"正式 RP 采用到位点径向偏差均值加 3 倍样本标准差。编码器 FK 以 torso_link 为基准。")
    return fig


def calibration_plot(d):
    c=d["calibration"]
    rows=c["rows"]
    fig=sheet("实机 18 点外参标定与残差",
              "K01–K18，位置拟合使用四球刚体原点，逐点留一用于检验固定外参的一致性")
    card(fig,(.042,.143,.414,.688),"转换到胸部系的四球刚体原点")
    ax=fig.add_axes([.055,.241,.386,.505],projection="3d")
    predicted=1000*np.array([r["predicted_torso_rb_m"] for r in rows])
    observed=1000*np.array([r["measured_torso_rb_m"] for r in rows])
    for a,b in zip(predicted,observed):
        segment=np.stack((a,b))
        ax.plot(*segment.T,c=MUTED,lw=1)
    ax.scatter(*predicted.T,facecolors="none",edgecolors=BLUE,marker="o",s=35,depthshade=False,label="编码器 FK 预测")
    ax.scatter(*observed.T,c=GREEN,marker="+",s=46,depthshade=False,label="动捕转换位置")
    ax.set_box_aspect(np.ptp(np.vstack((predicted,observed)),axis=0))
    ax.view_init(elev=21,azim=-67)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.set_pane_color((.94,.96,.97,1.))
    ax.set(xlabel="X（mm）",ylabel="Y（mm）",zlabel="Z（mm）")
    ax.tick_params(labelsize=8,pad=0)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.249,.179),frameon=False,ncol=2,fontsize=10)
    ax=panel(fig,(.484,.143,.462,.688),"各点拟合残差与留一残差",margins=(.055,.150,.021,.100))
    bars(ax,[r["point_id"] for r in rows],
         [[r["error_mm"] for r in rows],[r["loocv_error_mm"] for r in rows]],["全点拟合","留一验证"],(BLUE,"#b26830"))
    ax.set_ylim(0,1.26*c["loocv_max_error_mm"])
    ax.set_ylabel("三维位置残差（mm）")
    ax.tick_params(axis="x",labelrotation=45,labelsize=8)
    fig.text(.502,.222,f"拟合 RMSE  {c['rmse_mm']:.3f} mm     留一 RMSE  {c['loocv_rmse_mm']:.3f} mm",
             fontsize=13,weight="bold")
    fig.text(.502,.174,f"最大拟合残差  {c['max_error_mm']:.3f} mm（{c['max_point']}）"
             f"     最大留一残差  {c['loocv_max_error_mm']:.3f} mm",fontsize=10.5,color=MUTED)
    note(fig,f"{len(c['large_attitude_discrepancy_points'])} 点出现近 180° 的刚体姿态差。"
         f"用四球质心复算的拟合 RMSE 为 {c['marker_centroid_fit_rmse_mm']:.3f} mm。")
    return fig


def ap_plot(d):
    ap=d["ap"]
    names=[r["point_id"] for r in ap["points"]]
    fig=sheet("实机绝对定位精度 AP 与点间距 AD","D、E、F 各 20 次，正式结果使用 18 点标定的同一套外参")
    points_legend(fig,names)
    ax=panel(fig,(.042,.462,.523,.366),"20 次到位的绝对位置误差")
    for name,c,m in zip(names,COLORS,POINT_STYLES):
        visits=[r for r in ap["visits"] if r["point_id"]==name]
        ax.plot([r["trial"] for r in visits],[r["error_mm"] for r in visits],c=c,marker=m,ms=4,lw=1.4)
    ax.set(xlim=(.5,20.5),xticks=[1,5,10,15,20],xlabel="轮次",ylabel="距目标（mm）")
    ax=panel(fig,(.590,.462,.356,.366),"胸部系各轴均值偏差")
    bars(ax,names,[[r[f"d{k}_mm"] for r in ap["points"]] for k in "xyz"],["X","Y","Z"])
    ax.axhline(0,c=MUTED,lw=.8)
    ax.set_ylim(min(min(r[f"d{k}_mm"] for r in ap["points"]) for k in "xyz")*1.13,
                max(max(r[f"d{k}_mm"] for r in ap["points"]) for k in "xyz")*1.55)
    ax.set_ylabel("均值偏差（mm）")
    card(fig,(.042,.105,.523,.305),"位置与姿态摘要")
    ax=fig.add_axes([.062,.127,.480,.190])
    ax.set_axis_off()
    cells=[[r["point_id"],f"{r['ap_mm']:.3f}",f"{r['rp_mm']:.3f}",
            f"{r['angle_mean_deg']:.2f}° / {r['angle_max_deg']:.2f}°"] for r in ap["points"]]
    t=ax.table(cellText=cells,colLabels=["测点","AP（mm）","自身 RP（mm）","姿态均值 / 最大"],
               cellLoc="center",bbox=[0,0,1,1],colWidths=[.14,.19,.23,.44])
    t.auto_set_font_size(False)
    t.set_fontsize(10.5)
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if i==0:
            cell.set_facecolor("#e9f0f5")
            cell.set_text_props(weight="bold",color=INK)
    ax=panel(fig,(.590,.105,.356,.305),"三组点间距误差 AD",margins=(.048,.05,.018,.077))
    distances=ap["distances"]
    bars(ax,[r["point_a"]+"–"+r["point_b"] for r in distances],[[r["ad_mm"] for r in distances]],
         [""],(GREEN,),annotate=True,decimals=3)
    ax.axhline(0,c=MUTED,lw=.75)
    ax.set_ylim(min(0,min(r["ad_mm"] for r in distances)*1.15),max(r["ad_mm"] for r in distances)*1.3)
    ax.set_ylabel("均值间距减目标距（mm）")
    note(fig,"AP 取测点三维均值到目标点的距离。AD 由两测点均值间距计算，对共同刚体变换保持不变。")
    return fig


def overview_plot(d, config):
    totals=d["totals"]
    coverage=100*totals["valid_mocap_frames"]/totals["total_mocap_frames"]
    fig=sheet("实机三阶段总览与误差拆解",
              f"2026-12-05，{config['profile']} 档，{config['control_hz']:.0f} Hz，等待 {config['settle_s']:.1f} s 后取窗 {config['window_s']:.1f} s")
    kpis=[
        ("正式到位",f"{totals['formal_visits']} 次","RP、标定、AP 为 "+" / ".join(str(d["stages"][s]["visits"]) for s in ("rp","calib","ap"))),
        ("动捕刚体有效率",f"{coverage:.3f}%",f"{totals['valid_mocap_frames']:,} / {totals['total_mocap_frames']:,} 帧"),
        ("100 Hz 控制间隔",f"{totals['control']['median_ms']:.3f} ms",
         f"最大 {totals['control']['max_ms']:.3f} ms，超过 15 ms 共 {totals['control']['over_15ms']} 次"),
    ]
    for i,(heading,value,detail) in enumerate(kpis):
        x=.042+.310*i
        card(fig,(x,.686,.294,.146),heading)
        fig.text(x+.016,.745,value,fontsize=23,weight="bold",color=COLORS[i],va="center")
        fig.text(x+.016,.703,detail,color=MUTED,fontsize=10,va="center")
    ax=panel(fig,(.042,.128,.418,.513),"各轴实测峰值力矩",margins=(.051,.066,.022,.096))
    bars(ax,[f"J{i}" for i in range(1,8)],[d["stages"][s]["max_torque_percent"] for s in ("rp","calib","ap")],
         ["RP","标定","AP"])
    ax.set_ylim(0,1.40*max(totals["max_torque_percent"]))
    ax.set_ylabel("占 URDF 峰值的比例（%）")
    max_axis=int(np.argmax(totals["max_torque_percent"]))
    note(fig,f"整批最高为 J{max_axis+1}，{totals['max_torque_percent'][max_axis]:.2f}%。",.059,.144)
    rp=d["rp"]
    card(fig,(.489,.446,.457,.195),"RP 世界系 TCP 与编码器 FK")
    fig.text(.505,.548,f"{rp['encoder_energy_ratio']*100:.2f}%",fontsize=24,weight="bold",color=GREEN,va="center")
    fig.text(.622,.550,"固定胸部系的 FK 偏差能量占比",fontsize=12,va="center")
    fig.text(.505,.494,f"世界系 TCP 偏差 RMS  {np.sqrt(rp['energy_mm2']['world_tcp']):.3f} mm"
             f"    FK  {np.sqrt(rp['energy_mm2']['rotated_fk']):.3f} mm",fontsize=11,color=MUTED,va="center")
    fig.text(.505,.464,"本批次未采集独立胸部参考刚体。",fontsize=10,color=MUTED)
    ap=d["ap"]
    ax=panel(fig,(.489,.128,.457,.274),"AP 的固定刚体微调诊断",margins=(.052,.047,.021,.064))
    bars(ax,[r["point_id"] for r in ap["points"]],[[r["ap_mm"] for r in ap["points"]],
          [r["residual_ap_after_fk_fit_mm"] for r in ap["points"]]],["正式 AP","微调后残余"],(BLUE,GREEN),annotate=True,decimals=2)
    ax.set_ylim(0,1.45*max(r["ap_mm"] for r in ap["points"]))
    ax.set_ylabel("AP（mm）")
    stance=ap["stance_adjustment"]
    note(fig,f"诊断估计的胸部原点变化 {stance['translation_delta_norm_mm']:.2f} mm，旋转 "
         f"{stance['rotation_magnitude_deg']:.2f}°。最大 AD 为 {max(r['abs_ad_mm'] for r in ap['distances']):.3f} mm。")
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"data/results/real_20261205")
    parser.add_argument("--raw",type=Path,default=ROOT/"data/raw")
    parser.add_argument("--out",type=Path,default=ROOT/"docs/images")
    args=parser.parse_args()
    summary=json.loads((args.results/"full_summary.json").read_text())
    config=json.loads((args.raw/"rp/real_run.json").read_text())
    with (args.results/"rp/rp_visits.csv").open(encoding="utf-8",newline="") as handle:
        visits=list(csv.DictReader(handle))
    if config["profile"]!=summary["stages"]["rp"]["profile"]:
        raise ValueError("采集配置与三阶段统计来自不同记录")
    args.out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix="h2-report-font-") as temp:
        setup_font(temp)
        figures=(rp_plot(summary,visits),calibration_plot(summary),ap_plot(summary),overview_plot(summary,config))
        for figure,name in zip(figures,IMAGE_NAMES):
            figure.savefig(args.out/name,dpi=300)
            plt.close(figure)
            print(args.out/name,flush=True)


if __name__=="__main__":
    main()
