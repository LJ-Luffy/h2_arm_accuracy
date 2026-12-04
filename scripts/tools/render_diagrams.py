#!/usr/bin/env python3
"""用模型、装配记录、点表和闭环日志重绘八张中文核对图。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from matplotlib.ticker import MaxNLocator
from fontTools.ttLib import TTFont
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from build_models import ASSEMBLED, BOUNDS, H2, bracket_data, fmt, neck_data, quat, seal_mesh
from h2_accuracy.kinematics import BASE, WRIST
from h2_accuracy.urdf_dynamics import URDFTree, origin
from h2_control.model import ArmKinematics, TAU_MAX
from h2_control.standing import bench_box
from h2_sim.viewer import Playback, decorate

NAMES = (
    "01_H2坐标系与基系总览.png",
    "02_右腕TCP位置特写.png",
    "03_灵巧手直装核对.png",
    "04_手背中间四孔与四球支架.png",
    "05_化学工位点位与站立稳定.png",
    "06_连续平滑进近轨迹.png",
    "07_MuJoCo仿真预览.png",
    "08_点位选取依据与范围.png",
)
INK, MUTED, GRID = "#172e41", "#476274", "#dbe5eb"
PAPER, PANEL = "#f1f5f8", "#ffffff"
RED, GREEN, BLUE = "#ce4845", "#1f8065", "#2664b7"
AXES_COLORS = (RED, GREEN, BLUE)
STAGES = (
    ("rp", "RP 重复定位 A–C", "#b76a17", "o"),
    ("calib", "标定 K01–K18", "#277ead", "o"),
    ("ap", "AP 绝对定位 D–F", "#a24378", "^"),
)
JOINT_COLORS = ("#a86319", "#cc8236", "#99692d", "#7a58a2", "#177985", "#2786a0", "#ca4845")
JOINT_NAMES = ("肩俯仰", "肩横滚", "肩偏航", "肘", "腕横滚", "腕俯仰", "腕偏航")


def setup_font(folder):
    for weight in ("Regular", "Bold"):
        pattern = "Noto Sans CJK SC" if weight == "Regular" else "Noto Sans CJK SC:style=Bold"
        match = subprocess.check_output(["fc-match", "-f", "%{file}:%{index}", pattern], text=True)
        name, index = match.rsplit(":", 1)
        if "NotoSansCJK" not in name:
            raise RuntimeError("请安装 Noto Sans CJK SC 字体")
        path = Path(folder) / f"NotoSansCJKsc-{weight}.otf"
        with TTFont(name, fontNumber=int(index)) as font:
            font.save(path)
        font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": font_manager.FontProperties(fname=path).get_name(),
        "font.size": 12, "text.color": INK, "axes.labelcolor": INK,
        "axes.edgecolor": GRID, "grid.color": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
    })


def sheet(title, subtitle, size=(16, 10)):
    fig = plt.figure(figsize=size)
    fig.add_artist(Rectangle((.039, .883), .922, .002, transform=fig.transFigure,
                             color="#9db7c7", linewidth=0))
    fig.text(.040, .963, title, weight="bold", fontsize=26, va="top")
    fig.text(.042, .911, subtitle, color=MUTED, fontsize=12, va="center")
    return fig


def card(fig, rect, title=None):
    x, y, w, h = rect
    fig.add_artist(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.009",
        transform=fig.transFigure, facecolor=PANEL, edgecolor=GRID, linewidth=1,
        zorder=-2,
    ))
    if title:
        fig.text(x + .012, y + h - .022, title, weight="bold", fontsize=13, va="center")
    return x + .008, y + .008, w - .016, h - (.049 if title else .016)


def save(fig, output, index):
    fig.savefig(output / NAMES[index], dpi=188)
    plt.close(fig)
    print(output / NAMES[index], flush=True)


def camera(look_at, distance, azimuth, elevation, ortho=True):
    view = mujoco.MjvCamera()
    view.lookat[:] = look_at
    view.distance, view.azimuth, view.elevation = distance, azimuth, elevation
    view.orthographic = int(ortho)
    return view


def render(model, data, view, width, height, overlay=None, *, point_radius=.004, normalize_background=False):
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    with mujoco.Renderer(model, height=height, width=width, max_geom=1800) as renderer:
        renderer.update_scene(data, camera=view, scene_option=options)
        if overlay is not None:
            decorate(renderer.scene, overlay, point_radius)
        lens = mujoco.mjv_averageCamera(*renderer.scene.camera)
        pixels = renderer.render()
        position, forward, up = map(np.copy, (lens.pos, lens.forward, lens.up))
        right = np.cross(forward, up)
        near = lens.frustum_near
        vertical = lens.frustum_top - lens.frustum_bottom
        middle = (lens.frustum_top + lens.frustum_bottom) / 2
        horizontal = vertical * width / height
        orthographic = lens.orthographic
        center = lens.frustum_center
    # A polar orthographic static view exposes MuJoCo's neutral clear
    # color instead of the flat skybox. Keep that background consistent.
    if normalize_background and np.all(pixels[0, 0] == 127):
        pixels[np.all(pixels == 127, axis=-1)] = (232, 239, 244)

    def project(points):
        ray = np.asarray(points) - position
        scale = 1 if orthographic else near / (ray @ forward)
        x = .5 + (scale * (ray @ right) - center) / horizontal
        y = .5 - (scale * (ray @ up) - middle) / vertical
        return np.stack((width * x, height * y), axis=-1)
    return pixels, project


def inset(fig, rect, model, data, view, *, overlay=None, point_radius=.004, normalize_background=True):
    _, _, w, h = rect
    fw, fh = fig.get_size_inches()
    aspect = fw * w / (fh * h)
    height = min(1000, int(1700 / aspect))
    width = int(height * aspect)
    shot, project = render(model, data, view, width, height, overlay, point_radius=point_radius,
                           normalize_background=normalize_background)
    ax = fig.add_axes(rect)
    ax.imshow(shot, extent=(0, width, height, 0))
    ax.set_axis_off()
    return ax, project


def callout(ax, project, point, label, target, *, color=INK):
    ax.annotate(
        label, xy=project(point), xytext=target, textcoords="axes fraction",
        ha="left", va="center", fontsize=11, weight="bold", color=color,
        bbox=dict(boxstyle="round,pad=.32", fc="white", ec=GRID, alpha=.96),
        arrowprops=dict(arrowstyle="-", color=color, lw=1.05, shrinkB=2),
        zorder=12,
    )


def triad(ax, project, p, lengths, *, names=("＋X", "＋Y", "＋Z")):
    start = project(p)
    for direction, length, name, color in zip(np.eye(3), lengths, names, AXES_COLORS):
        end = project(p + direction * length)
        delta = end - start
        if np.linalg.norm(delta) < 8:
            continue
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.65),
                    zorder=8)
        offset = 9 * delta / np.linalg.norm(delta)
        ax.annotate(name, end, (offset[0], -offset[1]), textcoords="offset points",
                    ha="center", va="center", fontsize=9, weight="bold", color=color,
                    bbox=dict(fc="white", ec="none", alpha=.85, pad=0.8), zorder=9)


def line3(ax, project, points, **style):
    ax.plot(*project(points).T, **style)


def mark3(ax, project, point, size, color, **style):
    ax.scatter(*project(point).T, s=size, color=color, edgecolor="white", lw=1.1, zorder=9, **style)


def dimension(ax, project, a, b, text, nudge=(0, 8), color=MUTED):
    a, b = project([a, b])
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="<->", lw=1.2, color=color, shrinkA=0, shrinkB=0))
    ax.annotate(text, (a + b) / 2, nudge, textcoords="offset points", color=color,
                ha="center", va="center", fontsize=11, weight="bold",
                bbox=dict(fc="white", ec="none", alpha=.93, pad=1), zorder=9)


def scene(parts, *, seal=None, bench=None):
    """Static watertight visual meshes in the requested frame, using MuJoCo shading."""
    xml = ET.Element("mujoco")
    visual = ET.SubElement(xml, "visual")
    ET.SubElement(visual, "global", offwidth="1920", offheight="1080")
    ET.SubElement(visual, "headlight", ambient=".46 .46 .46", diffuse=".45 .45 .45", specular=".15 .15 .15")
    asset, world = (ET.SubElement(xml, tag) for tag in ("asset", "worldbody"))
    ET.SubElement(asset, "texture", type="skybox", builtin="flat",
                  rgb1=".91 .94 .96", width="16", height="16")
    for name, path, T, rgba in parts:
        args = dict(name=name, pos=fmt(T[:3, 3]), quat=quat(T[:3, :3]), rgba=rgba)
        if isinstance(path, (float, int)):
            ET.SubElement(world, "geom", type="sphere", size=fmt([path]), **args)
        else:
            ET.SubElement(asset, "mesh", name=name, file=str(path))
            ET.SubElement(world, "geom", type="mesh", mesh=name, **args)
    if seal is not None:
        seal_mesh(asset)
        ET.SubElement(world, "geom", type="mesh", mesh="wrist_seal", pos=fmt(seal), rgba=".21 .63 .35 1")
    if bench is not None:
        center, _, half = bench_box(bench)
        ET.SubElement(world, "geom", type="box", size=fmt(half), pos=fmt(center),
                      rgba=".32 .63 .70 .37")
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def h2_parts(tree, poses, frame, palette):
    for name, T in poses.items():
        visual = tree.links[name].find("visual")
        if visual is None:
            continue
        color = palette(name)
        if color is None:
            continue
        filename = Path(visual.find("geometry/mesh").get("filename")).name
        yield name, H2.parent / "meshes" / filename, frame @ T @ origin(visual.find("origin")), color


def direct_parts(*, fixtures=False, hand=True):
    tree = URDFTree(ASSEMBLED / "H2_wuji_hand2_rigid.urdf")
    wrist = tree.poses(WRIST)[0]
    pitch = tree.parent[WRIST].find("parent").get("link")
    pitch_frame = np.linalg.inv(origin(tree.parent[WRIST].find("origin")))
    yield from h2_parts(tree, {WRIST: np.eye(4), pitch: pitch_frame}, np.eye(4),
                        lambda _: ".71 .76 .78 1")
    for name, T in wrist.items():
        if name == WRIST:
            continue
        visual = tree.links[name].find("visual")
        if visual is None:
            continue
        if name.startswith("r_") and hand:
            mesh = (ASSEMBLED / visual.find("geometry/mesh").get("filename")).resolve()
            rgba = visual.find("material/color").get("rgba")
            color = ".105 .115 .13 1" if rgba == "0 0 0 1" else rgba
            yield name, mesh, T @ origin(visual.find("origin")), color
        elif fixtures and name in ("wrist_clamp", "marker_holder"):
            mesh = (ASSEMBLED / visual.find("geometry/mesh").get("filename")).resolve()
            yield name, mesh, T, ".17 .43 .69 1" if name == "wrist_clamp" else ".96 .48 .14 1"
        elif fixtures and name.startswith("marker_M"):
            radius = float(visual.find("geometry/sphere").get("radius"))
            yield name, radius, T, ".96 .97 .80 1"


def overview(output, workcell):
    tree = URDFTree(H2)
    poses = tree.poses("pelvis")[0]
    torso = np.linalg.inv(poses[BASE])
    arm = ArmKinematics()
    joints = arm.frames(np.zeros(7))[1]
    height = workcell["torso_height_m"]
    parts = h2_parts(tree, poses, torso,
                     lambda name: ".55 .76 .87 .48" if name in arm.links else ".74 .79 .82 .49")
    model, data = scene(parts)
    fig = sheet("H2 坐标系与基系总览",
                "官方 H2 零位站姿   ·   胸部基系与右臂 7 个关节   ·   坐标方向按机器人自身定义")
    for i, (title, az, el) in enumerate((("正面", 180, 0), ("右侧面", 90, 0), ("立体", 137, -9))):
        rect = card(fig, (.041 + .311 * i, .186, .295, .666), title)
        ax, project = inset(fig, rect, model, data, camera([.035, 0, -.285], 2.43, az, el))
        line3(ax, project, [joints[0], *joints[1:]], color="#326781", lw=2, alpha=.9, zorder=7)
        for j, (joint, color) in enumerate(zip(joints, JOINT_COLORS), 1):
            mark3(ax, project, joint, 44, color)
            if i == 1:
                shifts = [(29, 46), (-32, 31), (-37, 4), (-19, -31),
                          (0, -44), (26, -32), (55, -13)]
                ax.annotate(str(j), project(joint), shifts[j - 1], textcoords="offset points",
                            ha="center", va="center", weight="bold", fontsize=11, color=color,
                            bbox=dict(boxstyle="circle,pad=.24", fc="white", ec=color, lw=.8),
                            arrowprops=dict(arrowstyle="-", color=color, lw=.8), zorder=11)
        mark3(ax, project, np.zeros(3), 61, "#1c6584")
        if i == 0:
            dimension(ax, project, [0, -.54, -height], [0, -.54, 0], f"{height:.3f} m", (-8, 0))
            for z in [-height, 0]:
                line3(ax, project, [[0, -.54, z], [0, -.28, z]], color=MUTED, lw=.8, ls="--")
            callout(ax, project, [0, 0, 0], "torso_link\n腰部俯仰轴心", (.59, .55))
            ax.text(.07, .032, "双脚接地平面", transform=ax.transAxes, fontsize=10, color=MUTED)
        if i == 2:
            triad(ax, project, np.zeros(3), [.19, .22, .22])
            callout(ax, project, joints[-1], "右腕 TCP", (.68, .76), color=RED)
    for j, (name, color) in enumerate(zip(JOINT_NAMES, JOINT_COLORS), 1):
        x = .046 + (j - 1) * .126
        fig.text(x, .119, str(j), weight="bold", fontsize=13, color=color,
                 bbox=dict(boxstyle="circle,pad=.22", fc="white", ec=color, lw=.8))
        fig.text(x + .027, .124, name, va="center", fontsize=12)
    fig.text(.047, .063, "＋X 向前     ＋Y 向左     ＋Z 向上     ·     右腕 TCP 的内部位置见图 02。",
             color=MUTED, fontsize=11)
    save(fig, output, 0)


def wrist_tcp(output, cut):
    tree = URDFTree(H2)
    pose = tree.poses("pelvis")[0]
    parts = h2_parts(tree, {n: pose[n] for n in ("right_wrist_pitch_link", WRIST)},
                     np.linalg.inv(pose[WRIST]),
                     lambda n: ".45 .63 .76 .31" if n == WRIST else ".54 .58 .63 .36")
    model, data = scene(parts)
    end = cut["h2_face_center_wrist_m"][0]
    fig = sheet("右腕 TCP 位于第 7 轴的内部轴心",
                "腕偏航关节  ·  right_wrist_yaw_link  ·  红点是该局部坐标系的 (0, 0, 0)")
    views = [("正面 · 从银白前端沿 −X 看", 180, 0), ("右侧 · 显示轴向尺寸", 90, 0),
             ("俯视 · 沿 −Z 看", 90, -90), ("立体 · U 型叉口内的旋转轴", 133, -28)]
    for k, (title, az, el) in enumerate(views):
        x, y = .041 + .470 * (k % 2), .479 - .372 * (k // 2)
        rect = card(fig, (x, y, .450, .345), title)
        ax, project = inset(fig, rect, model, data, camera([.011, 0, -.003], .165, az, el))
        z0, z1 = np.array([0, 0, -.047]), np.array([0, 0, .052])
        if k != 2:
            line3(ax, project, [z0, z1], color=BLUE, lw=1.5, linestyle=(0, (4, 3)), zorder=7)
        else:
            ax.scatter(*project([0, 0, 0]), facecolor="none", edgecolor=BLUE, lw=1.5, s=205, zorder=7)
        triad(ax, project, np.zeros(3), [.027, .026, .032])
        mark3(ax, project, np.zeros(3), 91, RED)
        if k == 1:
            for xp in [0, end]:
                line3(ax, project, [[xp, 0, -.014], [xp, 0, -.053]], color=MUTED, ls=":", lw=1.05)
            dimension(ax, project, [0, 0, -.048], [end, 0, -.048], f"{end * 1000:.1f} mm", (0, -10))
            callout(ax, project, [end, 0, .017], "银白端面", (.74, .70))
        elif k == 0:
            callout(ax, project, [0, 0, 0], "TCP 原点", (.72, .34), color=RED)
            ax.text(.05, .105, "＋X 朝向观察者", transform=ax.transAxes, fontsize=10, color=RED)
        elif k == 2:
            callout(ax, project, [0, 0, 0], "腕偏航轴的俯视投影", (.64, .73), color=BLUE)
            ax.text(.05, .105, "＋Z 朝向观察者", transform=ax.transAxes, fontsize=10, color=BLUE)
        else:
            callout(ax, project, [0, 0, .036], "第 7 轴旋转轴线", (.69, .76), color=BLUE)
            callout(ax, project, [0, 0, 0], "U 型叉口内部", (.70, .30), color=RED)
    fig.text(.043, .060, "红点与蓝色轴线相交。沿轴向向前 54.5 mm 才到安装端面，灵巧手接在端面外侧。",
             fontsize=11, color=MUTED)
    save(fig, output, 1)


def direct_mount(output, cut):
    seal = np.array(cut["h2_face_center_wrist_m"])
    parts = list(direct_parts())
    model, data = scene(parts, seal=seal)
    detail = scene([row for row in parts if row[0] in (WRIST, "r_mount_neck", "r_wrist")], seal=seal)
    fig = sheet("Wuji Hand 2.2 直装核对",
                "银白手腕  →  绿色胶圈  →  黑色圆柱颈段  →  一字圆螺丝  →  黑色手掌与五指")
    rect = card(fig, (.041, .471, .568, .373), "手背正视 · 观察 −Y 侧")
    ax, project = inset(fig, rect, model, data, camera([.103, 0, .014], .37, 90, 0))
    callout(ax, project, [.018, -.026, .018], "H2 银白手腕", (.04, .78))
    callout(ax, project, [.061, -.011, .010], "黑色颈段\n实拍丝印 WH2JA01260717008", (.28, .84))
    callout(ax, project, [.116, -.017, .010], "手掌与五指", (.73, .67))
    callout(ax, project, [.078, -.016, .003], "一字螺丝位置", (.38, .15))
    rect = card(fig, (.041, .112, .568, .326), "另一侧正投影 · 腕端至 r_wrist 的轴向距离")
    ax, project = inset(fig, rect, model, data, camera([.096, 0, .009], .35, 270, 0))
    cut_x = seal[0]
    r_wrist_max_z = json.loads(BOUNDS.read_text())["r_wrist"]["max"][2]
    r_wrist_min_x = bracket_data()["T_wrist_r_wrist"][0][3] - r_wrist_max_z
    for x in (cut_x, r_wrist_min_x):
        line3(ax, project, [[x, 0, -.035], [x, 0, -.066]], color=MUTED, lw=.9, ls=":")
    dimension(ax, project, [cut_x, 0, -.063], [r_wrist_min_x, 0, -.063],
              f"{(r_wrist_min_x - cut_x) * 1000:.2f} mm", (0, -9))
    callout(ax, project, [.087, .011, .011], "颈段与手掌的接头", (.65, .77))
    rect = card(fig, (.634, .112, .328, .732), "腕口放大 · 线缆随手从侧槽引出")
    ax, project = inset(fig, rect, *detail, camera([.060, 0, .000], .156, 225, -56))
    callout(ax, project, seal + [0, .0138, 0], "绿色胶圈\n截面贴腕端 X = 54.533 mm", (.10, .83), color=GREEN)
    callout(ax, project, [.0595, 0, .019], "原 STL 线缆槽", (.08, .28), color="#3a6b99")
    callout(ax, project, [.071, .011, .013], "黑色颈段曲面", (.50, .12))
    fig.text(.043, .066, f"颈段轴向长 {cut['neck']['axial_span_mm']:.3f} mm，切面为 Wuji 原始 Z = {cut['cut_z_mm']:.3f} mm。丝印和一字槽位置沿用实拍标注。",
             color=MUTED, fontsize=11)
    save(fig, output, 2)


def hole_detail(fig, rect, assembly):
    ax = fig.add_axes(rect)
    ax.set(xlim=(-14, 15), ylim=(-22, 25), aspect="equal")
    ax.set_axis_off()
    selected = assembly["selected_mount"]
    rows = {c["id"].rsplit("_", 1)[-1]: c for c in assembly["candidates"]
            if c["id"].startswith("negative_y_rear_")}
    active = rows["center"]
    transform = np.asarray(active["T_wrist_holder"])
    center = transform[:3, 3]
    basis = transform[:3, [2, 0]].copy()
    basis *= np.sign([basis[0, 0], basis[2, 1]])
    points = {row: np.array([pair["center_wrist_m"] for pair in c["screw_pairs"]])
              for row, c in rows.items()}
    p = np.unique(np.round((np.vstack(list(points.values())) - center) @ basis * 1000, 3), axis=0)
    ax.add_patch(FancyBboxPatch((-7.2, -8.0), 14.4, 16.0, boxstyle="round,pad=.18,rounding_size=1.1",
                                facecolor="#e6f5ee", edgecolor=GREEN, linewidth=1.4))
    for x, y in p:
        active_hole = abs(y) < 8
        ax.add_patch(Circle((x, y), 1.8, facecolor="white", ec=GREEN if active_hole else "#7d99a8", lw=1.9))
        if active_hole:
            ax.add_patch(Circle((x, y), 1.7, fill=False, ec="#b75c21", lw=1.2, linestyle="--"))
            ax.scatter(x, y, c=GREEN, s=18)
    for mid, label, color in [(10, "上组", MUTED), (0, "中组", GREEN), (-10, "下组", MUTED)]:
        at = -8.8 if mid == 0 else -10.1
        ax.plot([at + .7, at, at, at + .7], [mid + 5, mid + 5, mid - 5, mid - 5], c=color, lw=1.2)
        ax.text(at - .5, mid, label, va="center", ha="right", color=color, fontsize=10, weight="bold")
    ax.annotate("", (4, 20), (-4, 20), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.1))
    ax.text(0, 20.6, "8 mm", ha="center", fontsize=10, color=MUTED)
    ax.annotate("", (9.7, 5), (9.7, -5), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.1))
    ax.text(10.3, 0, "10 mm", va="center", fontsize=10, color=MUTED)
    ax.text(0, -20.2, "绿色 4 孔用于安装", ha="center", color=GREEN, weight="bold", fontsize=11)
    assert selected == active["id"]


def fixtures(output, assembly):
    cut = neck_data()
    model, data = scene(list(direct_parts(fixtures=True, hand=False)), seal=cut["h2_face_center_wrist_m"])
    fig = sheet("手背中间四孔与四球支架",
                f"名义 Ø{assembly['marker_diameter_mm']:g} mm 反光球  ·  支架朝手腕后方  ·  中间四孔固定")
    centers = np.array([row["center_wrist_m"] for row in assembly["markers"].values()])
    views = [("手背正视", 90, 0), ("侧视", 135, 11), ("俯视", 91, -89), ("立体", 112, -28)]
    for k, (title, az, el) in enumerate(views):
        rect = card(fig, (.041 + .237 * (k % 2), .584 - .271 * (k // 2), .218, .251), title)
        ax, project = inset(fig, rect, model, data, camera([.023, -.034, .000], .186, az, el))
        if k == 0:
            offsets = [(13, 10), (-16, 9), (20, -10), (-18, -10)]
            for index, (center, shift) in enumerate(zip(centers, offsets), 1):
                ax.annotate(f"M{index}", project(center), shift, textcoords="offset points",
                            ha="center", va="center", color=INK, weight="bold", fontsize=10,
                            bbox=dict(boxstyle="round,pad=.14", fc="white", ec=GRID),
                            arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
        if k == 3:
            callout(ax, project, [.015, -.049, .012], "朝后（−X）", (.03, .18), color="#a5551e")
    rect = card(fig, (.517, .312, .445, .523), "夹具孔轴放大 · 四层孔组成上、中、下三组")
    hole_detail(fig, (rect[0], rect[1], .333, rect[3]), assembly)
    fig.text(.794, .766, "夹具 Ø3.6 mm\n支架 Ø3.4 / Ø6 mm\n球座 Ø2.4 / Ø4.3 mm",
             fontsize=11, color=MUTED, va="top")
    fig.text(.804, .415, "相邻两层为一组\n上下组各借用一层中间孔", fontsize=10, color=MUTED)
    _ = card(fig, (.041, .067, .921, .217))
    fig.text(.056, .261, "球心坐标（TCP 系，mm）", weight="bold", fontsize=12)
    for i, c in enumerate(centers):
        fig.text(.057, .221 - .037 * i, f"M{i+1}", color="#a5551e", weight="bold", fontsize=11)
        fig.text(.100, .221 - .037 * i, "   ".join(f"{v*1000:+.6f}" for v in c), fontsize=11)
    fig.text(.404, .261, "六条球心连线（mm）", weight="bold", fontsize=12)
    for i, (name, val) in enumerate(assembly["pair_distances_mm"].items()):
        fig.text(.405 + .128 * (i // 3), .221 - .040 * (i % 3), f"{name}   {val:.3f}", fontsize=10.7)
    fig.text(.688, .261, "刚体原点 T_tcp_rb", weight="bold", fontsize=12)
    fig.text(.688, .219, "平移（mm）", color=MUTED, fontsize=11)
    fig.text(.688, .183, "   ".join(f"{v*1000:+.6f}" for v in centers.mean(axis=0)), fontsize=10.8)
    fig.text(.688, .137, "旋转 xyzw    [0, 0, 0, 1]", fontsize=11)
    save(fig, output, 3)


def stage_points(ax, project, points):
    for stage, _, color, marker in STAGES:
        rows = points[stage]
        pos = np.array([p["target_position_m"] for p in rows])
        mark3(ax, project, pos, 55 if stage != "calib" else 29, color, marker=marker)


def stage_legend(fig, y):
    handles = [Line2D([0], [0], color=color, lw=0, marker=shape, label=label, markersize=7)
               for _, label, color, shape in STAGES]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.044, y), frameon=False,
               ncol=3, columnspacing=1.65, handletextpad=.5, fontsize=11)


def spatial_poses(output, points):
    work = points["workcell"]
    height = work["torso_height_m"]
    bench_height = work["bench_height_m"]
    com_radius = work["max_com_shift_mm"]
    geometry = points["geometry"]
    arm = ArmKinematics()
    full = arm.tree.poses("pelvis")[0]
    parts = h2_parts(arm.tree, full, np.linalg.inv(full[BASE]),
                     lambda n: ".61 .71 .77 .40" if not n.startswith(("r_", "marker_", "wrist_clamp", "marker_holder")) else None)
    model, data = scene(parts, bench=height)
    fig = sheet("化学工位点位与双脚站立稳定",
                f"胸部基系  ·  台面离地 {bench_height:.2f} m  ·  四个视角使用同一组右腕 TCP 目标")
    panels = [("立体", 139, -13, [0.16, -.12, -.26], 2.51),
              ("正面", 180, 0, [.13, -.09, -.28], 2.46),
              ("右侧面", 90, 0, [.27, -.12, -.28], 2.46),
              ("俯视", 90, -90, [.37, -.14, -.17], 1.61)]
    center, _, half = bench_box(height)
    near, far = center - half, center + half
    top = np.array([[near[0], near[1], far[2]], [far[0], near[1], far[2]],
                    [far[0], far[1], far[2]], [near[0], far[1], far[2]],
                    [near[0], near[1], far[2]]])
    for i, (title, az, el, aim, distance) in enumerate(panels):
        rect = card(fig, (.041 + .234 * i, .369, .218, .464), title)
        ax, project = inset(fig, rect, model, data, camera(aim, distance, az, el))
        line3(ax, project, top, color="#508e9b", lw=1.15, ls=(0, (4, 2)))
        stage_points(ax, project, points)
        if i == 0:
            callout(ax, project, [.53, -.49, far[2]], "实验台面", (.35, .20))
        if i == 2:
            top_limit = max(row["target_position_m"][2] for stage, *_ in STAGES for row in points[stage])
            low_limit = min(row["target_position_m"][2] for stage, *_ in STAGES for row in points[stage])
            for z in [low_limit, top_limit]:
                line3(ax, project, [[.208, 0, z], [.49, 0, z]], color=MUTED, lw=.8, ls=":")
            callout(ax, project, [.62, -.42, far[2]], f"离地 {bench_height:.2f} m", (.40, .22), color="#3c7788")
        if i == 3:
            triad(ax, project, np.array([0, 0, 0.]), [.17, .15, 0])
    stage_legend(fig, .342)
    rows = [row for stage, *_ in STAGES for row in points[stage]]
    xy = np.array([row["com_ground_xy_m"] for row in rows]) * 1000
    zero = np.array(work["zero_com_xy_m"]) * 1000
    foot = card(fig, (.041, .070, .264, .230), "双足支撑包络 · 地面俯视")
    ax = fig.add_axes([foot[0] + .019, foot[1] + .04, foot[2] - .031, foot[3] - .045])
    ax.set(aspect="equal", xlim=(-88, 211), ylim=(-182, 182))
    ax.add_patch(Polygon(np.array(work["support_polygon_xy_m"]) * 1000, fc="#edf4f7", ec="#7297aa", lw=1.1))
    for sole, text in zip(work["sole_contacts_torso_m"], ["左脚", "右脚"]):
        contact = np.array(sole)[:, :2] * 1000
        ax.add_patch(Polygon(contact, fc="#b7d4df", ec="#49768a", lw=.9))
        ax.text(*contact.mean(axis=0), text, ha="center", va="center", fontsize=10)
    ax.add_patch(Circle(zero, com_radius, color=GREEN, alpha=.22, lw=1))
    ax.scatter(*xy.T, s=10, c=GREEN)
    ax.set_axis_off()
    fig.text(.052, .080, "示意面积为两脚接触轮廓的凸包", color=MUTED, fontsize=9.5)

    small = card(fig, (.325, .070, .274, .230), "相对零位的 CoM 偏移 · 放大")
    ax = fig.add_axes([small[0] + .022, small[1] + .034, .117, small[3] - .035])
    lim = (-com_radius - 2, com_radius + 2)
    ticks = [-com_radius, 0, com_radius]
    ax.set(aspect="equal", xlim=lim, ylim=lim, xticks=ticks, yticks=ticks)
    ax.axhline(0, color=GRID, lw=.8); ax.axvline(0, color=GRID, lw=.8)
    ax.add_patch(Circle((0, 0), com_radius, fc="#e8f5ef", ec=GREEN, lw=1.1, ls="--"))
    for stage, _, color, shape in STAGES:
        delta = np.array([p["com_shift_xy_mm"] for p in points[stage]])
        ax.scatter(*delta.T, c=color, marker=shape, s=18, ec="white", lw=.4, zorder=3)
    ax.plot(0, 0, marker="+", c=INK, markersize=7, zorder=4)
    ax.tick_params(labelsize=8.5, length=2, pad=1)
    ax.set_xlabel("ΔX（mm）", fontsize=9, labelpad=1)
    ax.set_ylabel("ΔY（mm）", fontsize=9, labelpad=1)
    fig.text(.485, .149, f"虚线半径 {com_radius:g} mm\n十字为零位质心", color=MUTED, fontsize=9.8, va="center")

    _ = card(fig, (.621, .070, .341, .230), "24 点与路径")
    ylines = (.240, .201, .161, .122)
    low, high = geometry["ground_height_range_m"]
    path = points["paths"]["sim"]
    metrics = (f"TCP 离地     {low:.3f}–{high:.3f} m",
               f"点位加重后最大 ΔCoM     {geometry['max_com_shift_with_20pct_hand_mm']:.2f} mm",
               f"路径 ΔCoM 上界 {path['maximum_path_com_shift_bound_mm']:.2f} mm"
               f"  ·  支撑下界 {path['minimum_path_support_margin_bound_mm']:.2f} mm",
               f"四机四球视线     {geometry['visible_point_ray_checks']}/384 条")
    for y, line in zip(ylines, metrics):
        fig.text(.636, y, line, fontsize=11.5)
    save(fig, output, 4)


def timeline(ax, settle, dwell, labels=False):
    ax.axvspan(0, settle, color="#d7e7f4", alpha=.65, lw=0)
    ax.axvspan(settle, dwell, color="#ccebdc", alpha=.85, lw=0)
    for x, color in ((0, "#41677b"), (settle, GREEN), (dwell, GREEN)):
        ax.axvline(x, c=color, lw=.8, ls="--")
    if labels:
        for x, label in ((settle / 2, f"等待 {settle:.1f} s"),
                         ((settle + dwell) / 2, f"取窗 {dwell - settle:.1f} s")):
            ax.text(x, .94, label, ha="center", va="top", color=INK,
                    transform=ax.get_xaxis_transform(), fontsize=10.5)


def trajectory_plot(output, results):
    run = json.loads((results / "run.json").read_text())
    summary = json.loads((results / "summary.json").read_text())
    raw = np.genfromtxt(results / "trace.csv", names=True, delimiter=",")
    time = raw["time_after_arrival_s"]
    v = np.abs([raw[f"ref_v{i}_rad_s"] for i in range(1, 8)])
    settle, dwell = run["settle_s"], run["dwell_s"]
    fig = sheet("单段平滑进近与到位采样",
                "MuJoCo 受扰动闭环  ·  D → E 第 1 次进近  ·  0 s 为轨迹到位事件")
    card(fig, (.041, .446, .576, .394), "TCP 距离误差与稳态窗")
    ax = fig.add_axes([.100, .529, .494, .243])
    timeline(ax, settle, dwell, labels=True)
    ax.semilogy(time, np.maximum(raw["error_mm"], .001), c=INK, lw=1.65, label="闭环 TCP")
    ax.semilogy(time, np.maximum(raw["ref_error_mm"], .001), c=BLUE, ls="--", lw=1.3, label="规划 TCP")
    ax.axhline(.05, c="#666480", ls=":", lw=1.4)
    ax.text(.12, .071, "0.05 mm", color="#666480", fontsize=9)
    ax.set(xlim=(time[0], dwell), ylim=(.001, max(raw["error_mm"]) * 5), ylabel="距离误差（mm）")
    ax.set_xlabel("相对到位时间（s）", labelpad=4)
    ax.grid(alpha=.62, which="major")
    ax.legend(loc="upper center", bbox_to_anchor=(.55, -.26), ncol=2, fontsize=10,
              borderaxespad=0, frameon=False)

    card(fig, (.041, .075, .576, .335), "七轴指令速率与实际合速度")
    ax = fig.add_axes([.100, .172, .494, .184])
    timeline(ax, settle, dwell)
    for i, (line, color) in enumerate(zip(v, JOINT_COLORS), 1):
        ax.plot(time, line, c=color, lw=1.35, label=f"J{i}")
    ax.plot(time, raw["measured_speed_rad_s"], c=INK, ls=":", lw=1.45, label="实际合速度")
    ax.set(xlim=(time[0], dwell), ylabel="速率（rad/s）", xlabel="相对到位时间（s）")
    ax.grid(alpha=.62)
    ax.legend(loc="upper center", bbox_to_anchor=(.50, -.32), ncol=8, fontsize=9,
              borderaxespad=0, frameon=False, handlelength=1.25, columnspacing=.85)

    card(fig, (.642, .472, .320, .367), "最后 50 mm 进近")
    ax = fig.add_axes([.700, .592, .234, .182])
    timeline(ax, settle, dwell)
    ax.plot(time, raw["error_mm"], c=INK, lw=1.55)
    ax.plot(time, raw["ref_error_mm"], c=BLUE, ls="--", lw=1.35)
    entry = time[np.flatnonzero(raw["ref_error_mm"] < 50)[0]]
    ax.set(xlim=(entry, .25), ylim=(-1.5, 51), xlabel="相对到位时间（s）", ylabel="距离误差（mm）")
    ax.grid(alpha=.61)
    fig.text(.658, .533, "规划 TCP 距离单调下降", color=BLUE, fontsize=10.5)
    fig.text(.658, .497, f"{summary['visits']} 次有效到位中，闭环最大回升 "
             f"{summary['simulated_rebound_after_tcp_within_50mm_mm']:.3f} mm", fontsize=9.5, color=MUTED)

    card(fig, (.642, .075, .320, .363), f"{summary['visits']} 次到位的各轴力矩峰值")
    ax = fig.add_axes([.698, .151, .229, .225])
    used = np.array(summary["peak_torque_nm"])
    fraction = used / TAU_MAX * 100
    y = np.arange(7)
    ax.barh(y, np.full(7, 100), height=.62, color="#eaf0f4")
    ax.barh(y, fraction, height=.62, color=JOINT_COLORS)
    budget = run["controller_config"]["torque_fraction"] * 100
    ax.axvline(budget, color=MUTED, lw=1, ls="--")
    for j, (pc, nm) in enumerate(zip(fraction, used)):
        ax.text(pc + 2., j, f"{nm:.2f} N·m", fontsize=9, va="center")
    ax.set(yticks=y, yticklabels=[f"J{j}" for j in range(1, 8)], ylim=(6.6, -.6),
           xticks=[0, 25, 50, budget, 100], xlim=(0, 100), xlabel="占 URDF 峰值力矩的比例（%）")
    ax.tick_params(axis="both", labelsize=9, length=2)
    fig.text(.658, .090, f"虚线为软件预算 {budget:g}%。", color=MUTED, fontsize=10)
    save(fig, output, 5)


def preview(output, points):
    playback = Playback("rp", repeats=1)
    model, data = playback.plant.model, playback.plant.data
    dt = model.opt.timestep
    diameter = points["selection_criteria"]["nominal_marker_diameter_mm"]
    fig = sheet("MuJoCo 闭环仿真预览",
                f"重复定位 A–C 到位姿态  ·  Ø{diameter:g} mm 反光球  ·  局部画面采用同一观察方向")
    blue, gold = "#a7e7ff", "#ffd28e"
    for i, row in enumerate(points["rp"]):
        playback.advance(playback.move_ticks * dt + playback.settle_s)
        wrist = data.body(WRIST)
        center, R = wrist.xpos.copy(), wrist.xmat.reshape(3, 3).copy()
        if i == 0:
            rect = card(fig, (.041, .126, .574, .718), "实验台、H2 全身与 24 个目标")
            ax, project = inset(fig, rect, model, data, camera([.20, -.13, -.25], 2.44, 126, -12),
                                overlay=playback, point_radius=.008, normalize_background=False)
            callout(ax, project, [.58, -.43, -.312], "0.85 m 台面参考", (.58, .22), color="#315b67")
            callout(ax, project, center, "A 点的腕部", (.06, .67))
        normal = -R[:, 1]
        elevation = np.rad2deg(np.arcsin(np.clip(normal[2], -1., 1.)))
        rect = card(fig, (.640, .617 - .2455 * i, .322, .227),
                    f"{row['point_id']} 点 · 手背仰角 {elevation:.1f}°")
        ax, project = inset(fig, rect, model, data,
                            camera(center + R @ [.097, -.028, 0.], .44, 119, -16),
                            normalize_background=False)
        start = center + R @ [.109, -.034, 0.]
        for direction, color in ((normal, blue), (R[:, 0], gold)):
            ax.annotate("", project(start + direction * .075), project(start),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.65, shrinkA=0, shrinkB=0))
        if i < len(points["rp"]) - 1:
            playback.advance((playback.total_ticks - playback.visit_tick) * dt)
    stage_legend(fig, .077)
    fig.text(.651, .077, "蓝箭头  手背 −Y", color=BLUE, fontsize=10.5, va="center")
    fig.text(.808, .077, "金箭头  手指 +X", color="#996321", fontsize=10.5, va="center")
    save(fig, output, 6)


def waypoint_bounds(output, points):
    work, geometry = points["workcell"], points["geometry"]
    height = work["torso_height_m"]
    bench = 1000 * np.array(work["bench_xy_m"])
    bench_z = (work["bench_height_m"] - height) * 1000
    low, high = 1000 * np.array(work["torso_bounds_m"])
    rows = [row for stage, *_ in STAGES for row in points[stage]]
    xyz = 1000 * np.array([row["target_position_m"] for row in rows])
    actual_low, actual_high = xyz.min(axis=0), xyz.max(axis=0)
    fig = sheet("点位选取依据与范围",
                f"胸部基系 torso_link 离地 {height:.3f} m  ·  腕内 TCP  ·  台面离地 {work['bench_height_m']:.2f} m",
                size=(17, 11))
    handles = [Line2D([0], [0], color=GREEN, ls="--", label="候选边界"),
               Line2D([0], [0], color=INK, label="24 点包络")]
    handles.extend(Line2D([0], [0], color=color, lw=0, marker=shape, label=label)
                   for _, label, color, shape in STAGES)
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .853), ncol=5, frameon=False)

    card(fig, (.041, .465, .447, .356), "右侧视图 · 前伸与高度")
    card(fig, (.515, .465, .447, .356), "俯视图 · 前伸与侧向")
    for axis, rect, ylabel in ((2, [.094, .541, .313, .227], "胸部系 Z（mm）"),
                               (1, [.566, .541, .365, .227], "胸部系 Y（mm）")):
        ax = fig.add_axes(rect)
        ax.set_axisbelow(True)
        ax.grid(alpha=.75)
        ax.set(xlim=(min(low[0], bench[0, 0]) - 35, high[0] + 55),
               xlabel="胸部系 X（mm）", ylabel=ylabel)
        ymin = min(low[axis], bench_z if axis == 2 else bench[0, 1])
        ax.set_ylim(ymin - 30, high[axis] + 45)
        if axis == 2:
            ax.hlines(bench_z, bench[0, 0], bench[1, 0], color="#508e9b", linewidth=2.5)
            ground = ax.secondary_yaxis("right", functions=(lambda z: z / 1000 + height,
                                                             lambda z: (z - height) * 1000))
            ground.set_ylabel("离地高度（m）", labelpad=7)
            ground.yaxis.set_major_locator(MaxNLocator(nbins=7))
        else:
            ax.add_patch(Rectangle(bench[0], *(bench[1] - bench[0]), color="#508e9b", alpha=.12))
            ax.axvline(bench[0, 0], color="#508e9b", lw=1.2)
        for lo, hi, color, ls in ((low, high, GREEN, "--"), (actual_low, actual_high, INK, "-")):
            ax.add_patch(Rectangle((lo[0], lo[axis]), hi[0] - lo[0], hi[axis] - lo[axis],
                                   fill=False, ec=color, ls=ls, lw=1.25))
        for stage, _, color, shape in STAGES:
            group = points[stage]
            pos = 1000 * np.array([row["target_position_m"] for row in group])
            ax.scatter(pos[:, 0], pos[:, axis], c=color, marker=shape, s=34, ec="white", lw=.6, zorder=3)
            if stage != "calib":
                for row, p in zip(group, pos):
                    offset = (5, -12) if axis == 2 and p[axis] > 220 else (5, 4)
                    ax.annotate(row["point_id"], (p[0], p[axis]), offset, textcoords="offset points",
                                color=color, fontsize=9, weight="bold")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    fig.text(.055, .478, "蓝线为台面高度 · TCP 离地 "
             f"{geometry['ground_height_range_m'][0]:.3f}–{geometry['ground_height_range_m'][1]:.3f} m",
             color=MUTED, fontsize=10)
    fig.text(.529, .478, f"蓝色为台面范围 · 前沿 X = {bench[0, 0]:.0f} mm", color=MUTED, fontsize=10)

    limits = points["selection_criteria"]
    card(fig, (.041, .063, .370, .361), "自然关节范围与 RP / AP 朝向差异")
    bounds = limits["joint_bounds_deg"]["rp"]
    for i, (lo, hi) in enumerate(bounds[:4]):
        x = .055 + (i % 2) * .175
        y = .358 - (i // 2) * .032
        fig.text(x, y, f"J{i + 1} {JOINT_NAMES[i]}   {lo:+d}° 至 {hi:+d}°", fontsize=10)
    for i, (lo, hi) in enumerate(bounds[4:], 4):
        fig.text(.055 + (i - 4) * .115, .292, f"J{i + 1} {JOINT_NAMES[i]}  {lo:+d}° 至 {hi:+d}°",
                 fontsize=9.1)
    fig.text(.055, .258, f"手背可朝右或朝上，掌心不得朝天 · Z ≥ {limits['min_back_of_hand_z']:g}，"
             f"Y ≤ {limits['max_back_of_hand_y']:g}", color=MUTED, fontsize=9.8)
    columns = (.105, .178, .273, .344)
    for x, label in zip(columns, ("总姿态最小", "手背夹角范围", "手指最小", "仰角跨度")):
        fig.text(x, .215, label, color=BLUE, fontsize=9.4, weight="bold")
    for y, stage in ((.179, "rp"), (.145, "ap")):
        g = geometry[f"{stage}_orientation"]
        fig.text(.055, y, stage.upper(), weight="bold", fontsize=10)
        values = (f"{g['min_pair_orientation_deg']:.1f}°",
                  f"{g['min_pair_back_of_hand_deg']:.1f}–{g['max_pair_back_of_hand_deg']:.1f}°",
                  f"{g['min_pair_finger_direction_deg']:.1f}°", f"{g['back_of_hand_elevation_span_deg']:.1f}°")
        for x, val in zip(columns, values):
            fig.text(x, y, val, fontsize=9.7)
    gates = limits["rp_ap_orientation_lower_bounds_deg"]
    fig.text(.055, .102, f"总姿态 ≥{gates['min_pair_orientation_deg']:g}° · 手背 ≥"
             f"{gates['min_pair_back_of_hand_deg']:g}° 且最大 ≥{gates['max_pair_back_of_hand_deg']:g}°"
             f" · 手指 ≥{gates['min_pair_finger_direction_deg']:g}°",
             color=MUTED, fontsize=9)

    diameter = limits["nominal_marker_diameter_mm"]
    card(fig, (.437, .063, .525, .361), f"Ø{diameter:g} mm 四球 · 各点四机最差值")
    for rect, key, threshold, label, padding in (
        ([.477, .173, .205, .173], "max_camera_incidence_deg",
         limits["max_camera_incidence_deg"], "最大入射角（°）", 4.),
        ([.728, .173, .212, .173], "min_camera_2d_sep_diameters",
         limits["min_camera_2d_sep_diameters"], "最小球距 / 表观球径", .05),
    ):
        ax = fig.add_axes(rect)
        ax.set_axisbelow(True)
        ax.yaxis.grid(alpha=.75)
        ax.axhline(threshold, color=RED, ls="--", lw=1)
        start = 0
        for stage, _, color, shape in STAGES:
            group = points[stage]
            ax.scatter(np.arange(start, start + len(group)), [row[key] for row in group],
                       c=color, marker=shape, s=29, ec="white", lw=.4, zorder=3)
            start += len(group)
        values = [row[key] for row in rows] + [threshold]
        ax.set(xlim=(-.7, 23.7), ylim=(min(values) - padding, max(values) + padding),
               xticks=[1, 11.5, 22], xticklabels=["RP", "标定", "AP"],
               ylabel=label)
        ax.tick_params(axis="both", labelsize=9, length=2)
    checked = geometry["visible_point_ray_checks"]
    fig.text(.453, .128, f"四机视线 {checked}/{len(rows) * 16} 条  ·  最差入射角 "
             f"{geometry['max_camera_incidence_deg']:.2f}°（上限 {limits['max_camera_incidence_deg']:g}°）",
             color=MUTED, fontsize=10)
    fig.text(.453, .104, f"最小投影间距 {geometry['min_camera_2d_sep_diameters']:.3f} 倍球径"
             f"  ·  门槛 {limits['min_camera_2d_sep_diameters']:.2f} 倍，等效边缘净隙 "
             f"≥ {limits['min_camera_2d_edge_gap_equivalent_mm']:.2f} mm", color=MUTED, fontsize=10)
    fig.text(.453, .080, f"标定位置条件数 {geometry['calibration_condition_number']:.2f}"
             f"  ·  最小净空 {geometry['min_clearance_mm']:.1f} mm"
             f"  ·  最小双脚支撑裕度 {geometry['min_support_margin_mm']:.1f} mm", color=MUTED, fontsize=10)
    save(fig, output, 7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "data/results/arm_experiment")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/images")
    parser.add_argument("--figure", type=int, choices=range(1, 9), action="append")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        setup_font(temp)
        args.out.mkdir(parents=True, exist_ok=True)
        points = json.loads((ROOT / "config/waypoints.json").read_text())
        cut = neck_data()
        jobs = (
            (overview, points["workcell"]), (wrist_tcp, cut), (direct_mount, cut),
            (fixtures, bracket_data()), (spatial_poses, points), (trajectory_plot, args.results),
            (preview, points), (waypoint_bounds, points),
        )
        for i in args.figure or range(1, 9):
            render_figure, values = jobs[i - 1]
            render_figure(args.out, values)


if __name__ == "__main__":
    main()
