#!/usr/bin/env python3
"""重绘模型、装配、MuJoCo 预览和点位图。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Circle
from fontTools.ttLib import TTFont
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from build_models import H2, bracket_data, fmt, quat
from h2_accuracy.kinematics import BASE, WRIST
from h2_accuracy.urdf_dynamics import URDFTree, origin
from h2_sim.runtime import VISUAL_SCENE
from h2_sim.viewer import Playback, camera as playback_camera, decorate

OUT = ROOT / 'docs/images'
INK = '#152b3e'
MUTED = '#496374'
GRID = '#dae3eb'
STAGES = [
    ('rp', '重复定位 A–C', '#aa5a16', 'o'),
    ('calib', '基系标定 K01–K18', '#286d90', 'o'),
    ('ap', '绝对定位 D–F', '#954066', '^'),
]


def setup_font(folder):
    match = subprocess.check_output(
        ['fc-match', '-f', '%{file}:%{index}', 'Noto Sans CJK SC'], text=True
    )
    name, index = match.rsplit(':', 1)
    if 'NotoSansCJK' not in name:
        raise RuntimeError('请安装 Noto Sans CJK SC 字体')
    font_file = Path(folder) / 'NotoSansCJKsc.otf'
    with TTFont(name, fontNumber=int(index)) as font:
        font.save(font_file)
    font_manager.fontManager.addfont(font_file)
    family = font_manager.FontProperties(fname=font_file).get_name()
    plt.rcParams.update({
        'font.family': family, 'font.size': 11, 'text.color': INK,
        'axes.labelcolor': INK, 'axes.edgecolor': GRID, 'axes.grid': True,
        'grid.color': GRID, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'figure.facecolor': '#f7fafc',
    })


def figure(title, subtitle, size):
    fig = plt.figure(figsize=size)
    fig.text(.055, .954, title, fontsize=24, weight='bold', va='top')
    fig.text(.055, .888, subtitle, fontsize=11, va='top', color=MUTED)
    return fig


def save(fig, name):
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def camera(look_at, distance, azimuth, elevation):
    view = mujoco.MjvCamera()
    view.lookat[:] = look_at
    view.distance, view.azimuth, view.elevation = distance, azimuth, elevation
    return view


def render(model, data, view, width, height, overlay=None):
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=view, scene_option=options)
        if overlay:
            decorate(renderer.scene, overlay)
        lens = mujoco.mjv_averageCamera(*renderer.scene.camera)
        pixels = renderer.render()
        position, forward, up = map(np.copy, (lens.pos, lens.forward, lens.up))
        right = np.cross(forward, up)
        near = lens.frustum_near
        v_range = lens.frustum_top - lens.frustum_bottom
        v_center = (lens.frustum_top + lens.frustum_bottom) / 2
        h_range = v_range * width / height
        h_center = lens.frustum_center

    def project(point):
        ray = point - position
        scale = near / (ray @ forward)
        x = .5 + (scale * (ray @ right) - h_center) / h_range
        y = .5 - (scale * (ray @ up) - v_center) / v_range
        return width * x, height * y

    return pixels, project


def panel(fig, rectangle, shot):
    ax = fig.add_axes(rectangle)
    ax.imshow(shot)
    ax.set_axis_off()
    return ax


def tag(ax, text, xy, target, *, color=INK, line='#a9bfce', offset=False):
    return ax.annotate(text, xy=xy, xytext=target,
                       textcoords='offset points' if offset else 'data', color=color,
                       va='center', ha='left', fontsize=10,
                       bbox=dict(boxstyle='round,pad=.34', fc='#f7fafc', ec='#d3dfe8'),
                       arrowprops=dict(arrowstyle='-', color=line, lw=1.2))


def h2_front():
    tree = URDFTree(H2)
    poses = tree.poses('pelvis')[0]
    torso = np.linalg.inv(poses[BASE])
    model = ET.Element('mujoco')
    ET.SubElement(ET.SubElement(model, 'visual'), 'global', offwidth='900', offheight='1000')
    ET.SubElement(ET.SubElement(model, 'asset'), 'texture', type='skybox', builtin='flat',
                  rgb1='.88 .92 .95', width='64', height='64')
    asset = model.find('asset')
    world = ET.SubElement(model, 'worldbody')
    ET.SubElement(world, 'light', pos='1.5 -1.1 2', dir='-1 .3 -1', diffuse='.8 .8 .8')
    for name, pose in poses.items():
        visual = tree.links[name].find('visual')
        if visual is None:
            continue
        mesh = visual.find('geometry/mesh')
        file = H2.parent / 'meshes' / Path(mesh.get('filename')).name
        T = torso @ pose @ origin(visual.find('origin'))
        ET.SubElement(asset, 'mesh', name=name, file=str(file))
        right_arm = name == WRIST or name.startswith(('right_shoulder_', 'right_elbow_', 'right_wrist_'))
        color = '.32 .60 .75 1' if right_arm else '.72 .77 .81 1'
        ET.SubElement(world, 'geom', type='mesh', mesh=name, pos=fmt(T[:3, 3]), quat=quat(T[:3, :3]), rgba=color)
    m = mujoco.MjModel.from_xml_string(ET.tostring(model, encoding='unicode'))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    shot, project = render(m, d, camera([.04, 0, -.25], 2.62, 180, 0), 580, 900)
    fig = figure('H2 正面坐标系', '官方 H2 零位 · 正面投影', (10.3, 7))
    ax = panel(fig, [.055, .085, .51, .75], shot)
    wrist = torso @ poses[WRIST]
    for point, color, label, offset in [
        (np.zeros(3), '#245f85', '胸部基系', (61, 46)),
        (wrist[:3, 3], '#944561', '右腕 TCP', (-68, -43)),
    ]:
        at = project(point)
        ax.scatter(*at, s=65, c=color, edgecolors='white', linewidths=1.4, zorder=4)
        tag(ax, label, at, offset, color=color, line='#728899', offset=True)

    fig.text(.60, .705, '胸部基系', weight='bold', fontsize=15, color='#245f85')
    fig.text(.60, .662, 'torso_link', fontsize=12)
    fig.text(.60, .624, '+X 向前　+Y 向左　+Z 向上', fontsize=11, color=MUTED)
    fig.text(.60, .521, '右腕 TCP', weight='bold', fontsize=15, color='#944561')
    fig.text(.60, .478, WRIST, fontsize=12)
    pos = ', '.join(f'{v:.1f}' for v in 1000 * wrist[:3, 3])
    fig.text(.60, .439, f'零位位置 [{pos}] mm', fontsize=11, color=MUTED)

    axes = fig.add_axes([.62, .187, .25, .17])
    axes.set(xlim=(0, 1), ylim=(0, 1))
    axes.set_axis_off()
    for color, xy in [('#2b855b', (.86, .3)), ('#245f85', (.30, .85))]:
        axes.annotate('', xy=xy, xytext=(.30, .30),
                      arrowprops=dict(arrowstyle='->', color=color, linewidth=1.6))
    axes.text(.90, .30, '+Y', va='center', color='#2b855b', fontsize=12)
    axes.text(.30, .93, '+Z', ha='center', color='#245f85', fontsize=12)
    axes.scatter(.30, .30, s=110, linewidths=1.55, facecolor='white', edgecolor='#ac4939', zorder=5)
    axes.scatter(.30, .30, s=14, c='#ac4939', zorder=6)
    axes.text(.08, .02, '+X', color='#ac4939', fontsize=12)
    save(fig, 'h2_front_view_base_and_tcp.png')


def direct_mount(model, data):
    wrist = data.body(WRIST).xpos.copy()
    shot, project = render(model, data, camera(wrist+[.053, -.026, .005], .405, 125, -14), 1440, 710)
    fig = figure('Wuji Hand 2.2 直装', 'H2 右腕零位 · 从手背侧观察', (11.8, 6.7))
    ax = panel(fig, [.055, .095, .89, .735], shot)
    tag(ax, 'H2 银白手腕', project(wrist+[.022, -.028, .021]), (120, 105))
    tag(ax, '细颈与胶圈接缝', project(data.geom('wrist_seal').xpos + [0, -.014, -.003]), (755, 610))
    tag(ax, 'Wuji 手背', project(data.body('r_wrist').xpos + [.052, -.013, .017]), (1020, 110))
    fig.text(.055, .053, '黑色细颈与银白端口直接衔接。绿色为接缝定位示意。', color=MUTED, fontsize=10)
    save(fig, 'h2_wuji_hand2_assembly.png')


def bracket(model, data):
    assembly = bracket_data()
    mount = next(row for row in assembly['candidates'] if row['id'] == assembly['selected_mount'])
    wrist = data.body(WRIST).xpos.copy()
    shot, project = render(model, data, camera(wrist+[.055, -.028, .004], .37, 97, -7), 1050, 720)
    fig = figure('手背侧夹具与四球支架', '手腕 −Y 侧 · 支架朝后 · 下排四孔', (12.2, 7.2))
    ax = panel(fig, [.055, .337, .57, .495], shot)
    offsets = [(22, 25), (-47, 29), (22, -27), (-50, -24)]
    for (name, marker), shift in zip(assembly['markers'].items(), offsets):
        point = wrist + np.array(marker['center_wrist_m'])
        tag(ax, name, project(point), shift, offset=True)
    holes = fig.add_axes([.675, .343, .268, .473])
    holes.set_aspect('equal')
    holes.set(xlim=(-9, 9), ylim=(-10.5, 10.5))
    holes.set_axis_off()
    holes.set_title('螺丝孔轴向放大', fontsize=14, pad=12)
    screw = mount['screw_pairs']
    p = np.array([row['center_wrist_m'] for row in screw]) * 1000
    u, v = p[0] - p[1], p[0] - p[2]
    uv = (p - p.mean(axis=0)) @ np.column_stack((u/np.linalg.norm(u), v/np.linalg.norm(v)))
    for row, (x, y) in zip(screw, uv):
        holes.add_patch(Circle((x, y), mount['clamp_diameter_mm']/2, fill=False, ec='#2d5b77', lw=1.8))
        holes.add_patch(Circle((x, y), mount['holder_diameter_mm']/2, fill=False, ec='#cf6823', lw=1.3, ls='--'))
        holes.scatter(x, y, c=INK, s=9)
        holes.text(x + np.sign(x)*2.3, y, row['id'], ha='left' if x > 0 else 'right', va='center')
    holes.annotate('', xy=(4, 8), xytext=(-4, 8), arrowprops=dict(arrowstyle='<->', color=MUTED))
    holes.text(0, 8.4, '8 mm', ha='center', color=MUTED, fontsize=9)
    holes.annotate('', xy=(0, 5), xytext=(0, -5), arrowprops=dict(arrowstyle='<->', color=MUTED))
    holes.text(.45, -2.7, '10 mm', ha='left', color=MUTED, fontsize=9)
    holes.text(0, -8.5, '夹具 Ø3.6   /   支架 Ø3.4', ha='center', color=MUTED, fontsize=9)

    table = fig.add_axes([.055, .073, .89, .187])
    table.set_axis_off()
    table.set(ylim=(0, 1), xlim=(0, 1))
    table.text(0, .95, '球心坐标（手腕系，mm）', fontsize=13, weight='bold')
    for index, (name, marker) in enumerate(assembly['markers'].items()):
        x = .25 * index
        centers = ', '.join(f'{value*1000:.3f}' for value in marker['center_wrist_m'])
        table.text(x, .52, name, color='#a65424', fontsize=12, weight='bold')
        table.text(x, .15, f'[{centers}]', fontsize=10.5)
    save(fig, 'wrist_clamp_and_markers_assembly.png')


def preview():
    playback = Playback()
    playback.advance(4)
    model, data = playback.plant.model, playback.plant.data
    view = playback_camera()
    view.lookat[:], view.distance = [.18, -.18, .23], 1.23
    shot, project = render(model, data, view, 1440, 840, playback)
    fig = figure('MuJoCo 闭环预览', '演示进近中 · 彩色点为三阶段目标', (11.5, 7.25))
    ax = panel(fig, [.055, .045, .89, .795], shot)
    tag(ax, '手背四球', project(data.body('marker_M4').xpos), (-107, -25), offset=True)
    save(fig, 'mujoco_arm_preview.png')


def waypoint_views():
    data = json.loads((ROOT / 'config/waypoints.json').read_text())
    fig = figure('24 个测量点分布', 'TCP 位置 · 胸部基系 · 单位 mm', (11.5, 8))
    layout = fig.add_gridspec(2, 2, left=.091, right=.95, top=.817, bottom=.135, wspace=.25, hspace=.42)
    ax3 = fig.add_subplot(layout[0, 0], projection='3d')
    axes = [fig.add_subplot(layout[index]) for index in [(0, 1), (1, 0), (1, 1)]]
    dims = [(0, 1), (0, 2), (1, 2)]
    for ax, title, (a, b) in zip(axes, ['俯视', '右侧', '正面'], dims):
        ax.set(title=title, xlabel='XYZ'[a]+'（mm）', ylabel='XYZ'[b]+'（mm）')
        ax.set_axisbelow(True)
        ax.margins(.10)
    ax3.set(title='三维分布', xlabel='X（mm）', ylabel='Y（mm）', zlabel='Z（mm）')
    ax3.view_init(elev=23, azim=-62)
    ax3.set_box_aspect((1, 1.05, 1.4))
    handles = []
    for stage, label, color, shape in STAGES:
        rows = data[stage]
        pts = np.array([row['target_position_m'] for row in rows]) * 1000
        ax3.scatter(*pts.T, c=color, marker=shape, s=29, depthshade=False, edgecolors='white', linewidths=.4)
        for view_index, (ax, (a, b)) in enumerate(zip(axes, dims)):
            scatter = ax.scatter(pts[:, a], pts[:, b], c=color, marker=shape, label=label,
                                 s=38 if stage != 'calib' else 22, edgecolors='white', linewidths=.5, zorder=3)
            if ax is axes[0]:
                handles.append(scatter)
            if stage != 'calib':
                for row, point in zip(rows, pts):
                    point_id = row['point_id']
                    label_offsets = [{'B': (5, -13)}, {'B': (6, -12)}, {'A': (-12, 6), 'D': (5, -12)}]
                    ax.annotate(point_id, point[[a, b]], xytext=label_offsets[view_index].get(point_id, (4, 5)),
                                textcoords='offset points', fontsize=9, color=color)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.51, .039), ncol=3, frameon=False)
    save(fig, 'waypoints_3d_and_views.png')


def main():
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        setup_font(temp)
        h2_front()
        model = mujoco.MjModel.from_xml_path(str(VISUAL_SCENE))
        for index, body in enumerate(model.geom_bodyid):
            if model.body(body).name.startswith(('head_', 'left_')) or model.body(body).name == BASE:
                model.geom_group[index] = 3
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        direct_mount(model, data)
        bracket(model, data)
        preview()
        waypoint_views()


if __name__ == '__main__':
    main()
