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
| **化学工位与双脚支撑** | **点位选取依据与范围** |
| ![化学工位点位与站立稳定](docs/images/05_化学工位点位与站立稳定.png) | ![点位选取依据与范围](docs/images/08_点位选取依据与范围.png) |
| **连续进近与采样** | **MuJoCo 闭环预览** |
| ![连续平滑进近轨迹](docs/images/06_连续平滑进近轨迹.png) | ![MuJoCo 闭环仿真预览](docs/images/07_MuJoCo仿真预览.png) |

## 快速上手

在项目根目录准备 Python 3.12 虚拟环境（数值仿真和离线预检可直接使用随仓库提供的模型；打开 3D 窗口、录视频或截图前，需先下载一次官方网格）。

```bash
# 1. 创建项目隔离虚拟环境（Python 3.12）
uv venv --python 3.12

# 2. 在虚拟环境中安装 MuJoCo、CAD/STEP 解析及绘图依赖
uv pip install --python .venv/bin/python -r requirements-sim.txt

# 3. 下载官方 Wuji Hand 2.2 和 H2 可视化网格到本地缓存（只需执行一次，不入 Git）
python3 scripts/tools/fetch_wuji_hand2.py

# 4. 打开 MuJoCo 3D 交互窗口观看 H2 手臂移动过程（鼠标左/右键可旋转、平移，滚轮缩放）
#    --stage 可选 demo / rp / calib / ap / all；--loop 表示循环播放；可加 --speed 2 倍速观看
.venv/bin/python scripts/view_sim.py --stage demo --loop

# 5. 无窗口离屏录制演示视频（前 10 秒），同时保存末帧截图
#    --duration 录制秒数，--record 输出 MP4 路径，--snapshot 输出 PNG 路径
.venv/bin/python scripts/view_sim.py --stage demo --duration 10 \
  --record data/results/demo.mp4 --snapshot data/results/demo.png
```

## 日常使用

### 1. 模型查看、预检与仿真

```bash
# 打印右臂 7 关节参数、手腕零位坐标、手背中间四孔对齐坐标和 M1–M4 球心位置
.venv/bin/python scripts/inspect_model.py

# 实机上电前的离线安全预检（不连接机器人，只检查 24 点与 28 条路径的净空、限位与站立质心）
.venv/bin/python scripts/run_experiment.py --mode real --dry-run

# 在 MuJoCo 物理仿真中跑完 138 次有效到位（阶段 1 RP → 阶段 2 标定 → 阶段 3 AP）
# --evaluate 表示仿真结束后自动调用下方三个分析脚本并生成汇总 summary.json
.venv/bin/python scripts/run_experiment.py --mode sim --evaluate

# （可选维护命令）汇总核验仿真结果的误差、净空与力矩指标，输出 verification.json
.venv/bin/python scripts/tools/verify_sim.py --results data/results/arm_experiment

# （可选维护命令）在修改点位或控制参数后，按最新仿真日志重新绘制文档配图（需 Noto Sans CJK 字体）
.venv/bin/python scripts/tools/render_diagrams.py --results data/results/arm_experiment
```

仿真默认将日志和 `summary.json` 写入 `data/results/arm_experiment/`。

### 2. 实机执行

实机需安装宇树 H2 Python SDK，接好急停后按 [手臂控制与选点说明](docs/手臂控制与选点说明.md) 核对脚位、起始姿态和线缆，再把 `--interface` 改为现场连接机器人的网卡名：

```bash
# 通过 rt/arm_sdk 驱动实机按顺序执行三阶段动作，并保存机器人到位事件 events.csv 与关节日志 joints.csv
# 实机默认以 50% 增益和 50% 速度安全起步（可通过 --gain-scale 调整），--out 为日志输出目录
.venv/bin/python scripts/run_experiment.py --mode real --interface enp2s0 --out data/raw
```

### 3. 动捕离线精度分析（三阶段）

将三个阶段的 OptiTrack Take 分别导出为 `rp_mocap.csv`、`calib_mocap.csv`、`ap_mocap.csv`（已与机器人时间轴对齐），并准备好现场四球偏移文件 `data/raw/offset.yaml`（可基于 `config/mount_and_markers.yaml` 导出），依次执行：

```bash
out=data/results/analysis

# 阶段 1：计算 A/B/C 三点各 20 次的重复定位精度 RP，输出 rp_summary.csv 和三轴偏差曲线图
#   --mocap 动捕 CSV，--events 机器人到位时刻 CSV，--out 结果输出目录
.venv/bin/python scripts/eval_repeatability.py \
  --mocap data/raw/rp_mocap.csv --events data/raw/events.csv --out "$out/rp"

# 阶段 2：用 K01–K18 共 18 个姿态标定动捕世界系与胸部基系的转换关系，输出 world_to_torso_calib.yaml 与留一误差
#   --joints 机器人 7 关节实测反馈 CSV，--offset 右腕 TCP 到四球刚体的偏移 YAML
.venv/bin/python scripts/calibrate_world_to_torso.py \
  --mocap data/raw/calib_mocap.csv --events data/raw/events.csv \
  --joints data/raw/joints.csv --offset data/raw/offset.yaml --out "$out/calib"

# 阶段 3：计算独立三点 D/E/F 各 20 次的绝对定位精度 AP 与点间距误差 AD，输出 ap_summary.csv 和误差图
#   --waypoints 理论目标点表 JSON，--calibration 阶段 2 算出的世界系↔胸部系标定文件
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
