# 宇树 H2 右臂定位精度

本项目用 OptiTrack 测量 H2 右臂在化学实验台工位的重复定位精度（RP）、绝对定位精度（AP）和点间距误差（AD）。24 个目标按双脚固定站姿规划。MuJoCo 可演练完整的 138 次有效到位，也可快速查看 6 个代表点。

## 核心结论与参数速览

### 坐标系与安装

| 项目 | 参数 |
| --- | --- |
| 胸部基系 | `torso_link`，双足零位时离地 **1.162 m**。+X 向前，+Y 向左，+Z 向上。 |
| 右腕 TCP | `right_wrist_yaw_link`，原点为第 7 轴内部轴心，沿局部 +X 到银白端面 **54.53 mm**。 |
| 灵巧手与支架 | Wuji Hand 2.2 保留黑色圆柱颈段直装。四球支架装在手背 `−Y` 侧的中间四孔。 |
| `T_tcp_rb` | 四球刚体系到 TCP 的变换，平移 `[0.030655603485, −0.060438263915, +0.000117606041] m`，旋转 xyzw `[0, 0, 0, 1]`。 |

| 名义球心（TCP 系） | X（mm） | Y（mm） | Z（mm） |
| --- | ---: | ---: | ---: |
| M1 | 44.528657 | −52.950678 | +27.559124 |
| M2 | 4.529032 | −52.914877 | +27.728535 |
| M3 | 44.295717 | −52.950469 | −27.440382 |
| M4 | 29.269007 | −82.937032 | −27.376853 |

名义球径为 9.5 mm。现场应核对实际球径、M1–M4 编号和 Motive 刚体轴向，按实测球心更新偏移。[安装配置](config/mount_and_markers.yaml) · [模型与装配说明](docs/模型与装配说明.md) · [动捕操作指南](docs/动捕操作指南.md)

### 化学工位、站立与仿真

| 项目 | 结果 |
| --- | --- |
| 24 个 TCP 目标 | 胸部系 X 0.035 至 0.450、Y −0.451 至 −0.118、Z −0.112 至 0.270 m。离地 **1.050–1.432 m**，旧版 **1.104–1.380 m**，最低点降低约 **54 mm**。 |
| 净空与硬限位 | 点位最小净空 **30.37 mm**，最小硬限位裕度 **16.57°**。规划路径的净空和限位裕度保守下界分别为 **17.26 mm**、**15.02°**。 |
| 站立与四机视线 | 点位最大 ΔCoM **16.27 mm**，最小支撑裕度 **61.75 mm**。轨迹 ΔCoM 上界 **17.20 mm**，支撑裕度下界 **61.45 mm**。24 点与仿真、实机两种顺序下的 28 条规划路径采样均通过四机四球视线核对。 |
| 18 点标定 | 位置条件数 **1.75**，含三轴球组偏移修正的条件数 **5.39**。 |
| 控制 | 100 Hz 分轴 PD、重力前馈、自适应稳态补偿，主段与末段连续平滑衔接。实机以 **50% 增益、50% 规划速度**起步。 |
| MuJoCo 到位误差 | 138 次位置误差 **0.0101–0.0362 mm**（均值 **0.0253 mm**），最大姿态误差 **0.0069°**。最高力矩比例 **19.67%**。 |

固定零位站姿下，腕内 TCP 的几何下界为 **1.0247 m**。低位搜索向台面前沿的身体侧延伸，给手掌与指尖留出净空。[正式点表](config/waypoints.json) · [工位与几何复核](docs/手臂控制与选点说明.md#化学工位与双脚站姿)

仿真误差取到位后 2.5–3.5 s 的腕内 TCP 位置距离和姿态夹角均值，峰值力矩按各轴 URDF 峰值计算。站立裕度依据整机质心与鞋底接触包络，实机站姿与视线在现场核对。[手臂控制与选点说明](docs/手臂控制与选点说明.md)

### 实验室 121 无线连接

操作电脑接入 **`AIchem_bot`**，Wi-Fi 密码为 `REDACTED_LOCAL_CREDENTIAL`，网关为 `192.168.203.1`。

| 板卡 | 无线地址 | 机内有线 | SSH 登录 | SSH 密码 |
| --- | --- | --- | --- | --- |
| PC1（运控） | — | `192.168.123.161` | — | — |
| **PC2（本项目）** | **`192.168.203.96/24`** | `eth0` · `192.168.123.162` | `unitree@192.168.203.96` | `REDACTED_LOCAL_CREDENTIAL` |
| PC3（Thor） | `192.168.203.86/24` | `eth10` · `192.168.123.163` | `unitree@192.168.203.86` | REDACTED_LOCAL_CREDENTIAL |

[连接配置](config/robot_connection.yaml) · [同步、运行与回传命令](#实机无线操作)

## 仿真快速上手

在项目根目录准备 Python 3.12 环境。终端闭环仿真和离线预检使用仓库自带的物理模型。打开 3D 场景或录制画面前，先下载官方网格。

```bash
# 创建 Python 3.12 虚拟环境
uv venv --python 3.12

# 安装 MuJoCo、数值计算和绘图依赖
uv pip install --python .venv/bin/python -r requirements-sim.txt

# 快速跑 A/B/C/D/E/F 各一次，逐点打印到位误差
.venv/bin/python scripts/run_experiment.py --mode sim --stage demo

# 完整运行 RP、标定和 AP，终端输出逐点误差与各阶段汇总
.venv/bin/python scripts/run_experiment.py --mode sim
```

`--stage rp`、`--stage calib`、`--stage ap` 可单独运行一个阶段。默认仿真输出到终端。需要三阶段动捕 CSV、误差图和离线汇总时，加入 `--evaluate`（全阶段，默认写入 `data/results/arm_experiment/`）。

```bash
# 下载 H2 与 Wuji Hand 2.2 可视化网格，首次打开 3D 场景前执行
python3 scripts/tools/fetch_wuji_hand2.py

# 在 MuJoCo 窗口循环观看六个目标点，鼠标旋转、平移和缩放
.venv/bin/python scripts/view_sim.py --stage demo --loop

# 离屏录制前 10 模拟秒，同时保存末帧截图
.venv/bin/python scripts/view_sim.py --stage demo --duration 10 \
  --record data/results/demo.mp4 --snapshot data/results/demo.png
```

## 实机无线操作

1. 操作电脑接入实验室 121 的 `AIchem_bot`。在**操作电脑的项目根目录**同步到 PC2，再用上表的账号登录。

   ```bash
   # 同步到 PC2 项目目录，保留两端各自的采集数据、虚拟环境和网格缓存
   rsync -a --exclude='.git/' --exclude='.venv/' --exclude='__pycache__/' \
     --exclude='data/raw/' --exclude='data/processed/' --exclude='data/results/' \
     --exclude='models/h2/meshes/' --exclude='models/wuji_hand2/cache/' \
     --exclude='models/wuji_hand2/vendor/' ./ unitree@192.168.203.96:~/h2_arm_accuracy/

   # 无线登录 PC2
   ssh unitree@192.168.203.96
   ```

2. 在 **PC2** 准备 Python 3、NumPy、SciPy、PyYAML 和支持 H2 的宇树 Python SDK。核对双脚、起始姿态、台面前沿、线缆与现场急停，启动 Motive 录制，再运行下列命令。SSH 经 Wi-Fi，PC2 以 100 Hz 通过机内有线 `eth0` 向 PC1 发 `rt/arm_sdk`，控制数据走机内直连。在现场网络不同的情况下，用 `--interface` 覆盖默认网口。[实机预检与操作细节](docs/手臂控制与选点说明.md#实机无线操作)

   ```bash
   # 在 PC2 进入已同步的项目
   cd ~/h2_arm_accuracy

   # 离线预检 24 个目标及 28 条规划路径
   python3 scripts/run_experiment.py --mode real --dry-run

   # 以默认半增益和半速执行，记录到位事件和关节数据
   python3 scripts/run_experiment.py --mode real --out data/raw
   ```

3. 采集结束后，在**操作电脑的项目根目录**拉回原始日志，并导出同一轮的 Motive CSV。

   ```bash
   # 拉回 PC2 的 events.csv、joints.csv 和同轮原始记录
   rsync -a unitree@192.168.203.96:~/h2_arm_accuracy/data/raw/ ./data/raw/
   ```

## 动捕离线分析

将时间轴对齐的 Motive 记录导出为 `rp_mocap.csv`、`calib_mocap.csv`、`ap_mocap.csv`，把现场复核的四球偏移保存为 `data/raw/offset.yaml`。[数据格式说明](docs/数据格式说明.md)

```bash
# 设置三阶段分析的输出根目录
out=data/results/analysis

# 计算 A/B/C 三点各 20 次的重复定位精度，输出 RP 表和三轴偏差曲线
.venv/bin/python scripts/eval_repeatability.py \
  --mocap data/raw/rp_mocap.csv --events data/raw/events.csv --out "$out/rp"

# 用 K01–K18 标定动捕世界系到胸部基系的变换，并计算留一误差
.venv/bin/python scripts/calibrate_world_to_torso.py \
  --mocap data/raw/calib_mocap.csv --events data/raw/events.csv \
  --joints data/raw/joints.csv --offset data/raw/offset.yaml --out "$out/calib"

# 计算独立 D/E/F 各 20 次的绝对定位精度及点间距误差
.venv/bin/python scripts/eval_accuracy.py \
  --mocap data/raw/ap_mocap.csv --events data/raw/events.csv \
  --waypoints config/waypoints.json --offset data/raw/offset.yaml \
  --calibration "$out/calib/world_to_torso_calib.yaml" --out "$out/ap"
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
