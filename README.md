# 宇树 H2 右臂定位精度

本项目用 OptiTrack 测量 H2 右臂在化学实验台工位的重复定位精度（RP）、绝对定位精度（AP）和点间距误差（AD）。24 个目标按双脚固定站姿规划，可用 MuJoCo 演练 138 次有效到位。

胸部基系为 `torso_link`。TCP 在右腕第 7 轴内部的旋转中心，沿当地 `+X` 前行 54.533 mm 到银白安装端面。Wuji Hand 2.2 保留带序列号与线缆槽的黑色颈段。四球支架朝后安装在手背 `−Y` 侧的中间四孔。

24 个 TCP 目标离地 **1.104–1.380 m**。最新 138 次受扰动到位的最大 RP 为 **0.03520 mm**、标定 RMSE 为 **0.00715 mm**、最大 AP 为 **0.03003 mm**。全部在到位后 0.43 s 内进入 0.05 mm 误差带并保持到取窗结束。[实验结果与限位数据](docs/手臂控制与选点说明.md)

![MuJoCo 闭环仿真预览](docs/images/07_MuJoCo仿真预览.png)

## 目录结构

```text
models/
  h2/                      宇树官方 URDF 与网格清单
  wuji_hand2/               舞肌官方来源与右手模型快照
  bracket/                  原始 STEP、孔位与惯量、轻量 STL
  assembled/               合成 URDF、颈段切面记录与 MuJoCo 场景
config/                     控制、安装偏移、点位、仿真物理与相机
scripts/
  view_sim.py               打开 MuJoCo 窗口，也可录视频或截图
  run_experiment.py         离线预检、闭环仿真和实机执行
  eval_repeatability.py     阶段 1 · 重复定位精度
  calibrate_world_to_torso.py  阶段 2 · 标定世界系和胸部系
  eval_accuracy.py          阶段 3 · 绝对定位精度和点间距
  inspect_model.py          查看关节、螺丝孔和四球偏移
  tools/                    模型维护
src/                        分析、控制与仿真源码
docs/                       四份专题文档与配图
data/                       原始记录、中间数据与分析结果
tests/                      自动测试
```

## 装配、点位与轨迹

| 基系与整机 | 腕偏航轴内的 TCP |
| --- | --- |
| ![H2 正面、侧面与立体坐标系](docs/images/01_H2坐标系与基系总览.png) | ![四视角右腕 TCP 位置](docs/images/02_右腕TCP位置特写.png) |
| **绿圈、颈段与线缆槽** | **手背中间四孔与四球** |
| ![灵巧手直装核对](docs/images/03_灵巧手直装核对.png) | ![手背中间四孔与四球支架](docs/images/04_手背中间四孔与四球支架.png) |
| **化学工位与双脚支撑** | **连续进近与采样** |
| ![化学工位点位与站立稳定](docs/images/05_化学工位点位与站立稳定.png) | ![连续平滑进近轨迹](docs/images/06_连续平滑进近轨迹.png) |

## 快速上手

在项目根目录准备 Python 3.12 虚拟环境。数值仿真和离线预检可直接使用随仓库提供的模型。打开窗口、录视频或截图前，下载一次官方网格。

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-sim.txt
python3 scripts/tools/fetch_wuji_hand2.py

# 打开窗口循环播放，鼠标可旋转、缩放和平移
.venv/bin/python scripts/view_sim.py --stage demo --loop

# 离屏录制前 10 秒，同时保存末帧
.venv/bin/python scripts/view_sim.py --stage demo --duration 10 \
  --record data/results/demo.mp4 --snapshot data/results/demo.png
```

## 日常使用

```bash
# 查看关节、四球坐标和螺丝孔
.venv/bin/python scripts/inspect_model.py

# 按实机顺序离线预检，然后可单独跑 138 次到位仿真和分析
.venv/bin/python scripts/run_experiment.py --mode real --dry-run
.venv/bin/python scripts/run_experiment.py --mode sim --evaluate
.venv/bin/python scripts/tools/verify_sim.py --results data/results/arm_experiment
.venv/bin/python scripts/tools/render_diagrams.py --results data/results/arm_experiment
```

仿真默认将日志和 `summary.json` 写入 `data/results/arm_experiment/`。重绘配图需安装 Noto Sans CJK SC 字体。实机使用宇树 H2 Python SDK，接好急停后核对脚位、起始姿态和线缆，再填现场网卡名。[手臂控制与选点说明](docs/手臂控制与选点说明.md)

```bash
.venv/bin/python scripts/run_experiment.py --mode real --interface enp2s0 --out data/raw
```

将三个 Take 导出为 `rp_mocap.csv`、`calib_mocap.csv`、`ap_mocap.csv`，准备现场刚体偏移 `data/raw/offset.yaml`。以下命令使用已和机器人日志对齐的动捕 CSV，三个阶段共用机器人时间轴。仿真日志自带用于该次运行的偏移。

```bash
out=data/results/analysis
.venv/bin/python scripts/eval_repeatability.py \
  --mocap data/raw/rp_mocap.csv --events data/raw/events.csv --out "$out/rp"
.venv/bin/python scripts/calibrate_world_to_torso.py \
  --mocap data/raw/calib_mocap.csv --events data/raw/events.csv \
  --joints data/raw/joints.csv --offset data/raw/offset.yaml --out "$out/calib"
.venv/bin/python scripts/eval_accuracy.py \
  --mocap data/raw/ap_mocap.csv --events data/raw/events.csv \
  --waypoints config/waypoints.json --offset data/raw/offset.yaml \
  --calibration "$out/calib/world_to_torso_calib.yaml" --out "$out/ap"
```

## 详细文档

- [模型与装配说明](docs/模型与装配说明.md) · 关节、直装、螺丝与四球偏移。
- [手臂控制与选点说明](docs/手臂控制与选点说明.md) · 控制参数、24 点坐标和仿真结果。
- [动捕操作指南](docs/动捕操作指南.md) · 四相机、L-Frame、刚体与录制。
- [数据格式说明](docs/数据格式说明.md) · CSV、点位表和时间对齐。
