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
| 24 个 TCP 目标 | 离地 **1.058–1.434 m**。胸部系 X/Y/Z 跨度 **412 / 290 / 376 mm**。 |
| RP/AP 朝向 | 组内最小三维姿态角分别为 **50.1° / 55.9°**。手背仰角分别跨 **37.7° / 44.0°**。 |
| 净空与站立 | 点位最小净空 **29.32 mm**，最小硬限位裕度 **18.17°**。灵巧手增重 20% 时，最大 ΔCoM **16.05 mm**，最小双脚支撑裕度 **65.54 mm**。 |
| 手背与四机视线 | 手背朝右或右上，掌心朝内或朝下。24 点通过 **384/384** 条视线检查，四机最大入射角 **58.69°**，最小图像球距 **2.001 倍球径**。 |
| 18 点标定 | 位置条件数 **2.17**，使用由 CAD 和现场 Motive 四球测量提供的安装偏移。 |
| 控制与取窗 | 100 Hz 分轴 PD、重力前馈和稳态积分。每段 Minimum-Jerk 直达，等待 **1.0 s** 后取 **1.0 s** 数据。 |
| MuJoCo 受扰动闭环 | **138/138** 次在 **0.94 s** 内稳定进入 **0.05 mm** 误差带，稳态窗内最大误差 **0.0435 mm**。最高力矩比 **19.34%**。 |

固定零位站姿下，腕内 TCP 的几何下界为 **1.0247 m**。低位点靠近台面前沿的身体侧，给手掌和指尖留出净空。[正式点表](config/waypoints.json) · [选点及三阶段结果](docs/手臂控制与选点说明.md)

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

操作电脑接入实验室 Wi-Fi，从项目根目录同步到 PC2。实机运行需要 Python 3、NumPy、SciPy、PyYAML 和支持 H2 的宇树 Python SDK。PC2 默认从 `eth0` 向 PC1 收发运控数据，可用 `--interface` 覆盖。[实机控制与归位细节](docs/手臂控制与选点说明.md#实机无线操作)

```bash
# 从操作电脑同步项目，保留两端各自的原始记录和缓存
rsync -a --exclude='.git/' --exclude='.venv/' --exclude='__pycache__/' \
  --exclude='data/raw/' --exclude='data/processed/' --exclude='data/results/' --exclude='data/real_check/' \
  --exclude='models/h2/meshes/' --exclude='models/wuji_hand2/cache/' \
  --exclude='models/wuji_hand2/vendor/' ./ unitree@192.168.203.96:~/h2_arm_accuracy/

# 从操作电脑登录 PC2
ssh unitree@192.168.203.96
# 在 PC2 进入项目目录
cd ~/h2_arm_accuracy

# 1. 离线预检 24 点与轨迹，机器人可断电
python3 scripts/run_experiment.py --mode real --dry-run

# 2. 运控反馈上线后、Arm SDK 接管前，只读检查 FSM、关节、力矩与过渡净空
python3 scripts/check_real.py status

# 3. 用 35% 右臂增益原地保持
python3 scripts/check_real.py probe --hold-only --out data/real_check/hold
# 保持稳定后，试做 J4 的 0.03 rad 往返
python3 scripts/check_real.py probe --joint 4 --step-rad 0.03 --out data/real_check/probe

# 4. RP 单次走位，读 FK 误差、看球影后按回车继续
python3 scripts/check_real_rp.py --confirm
# 检查 K01–K18，每点人工确认
python3 scripts/check_real_calib.py --confirm
# 检查 D–F，每点人工确认
python3 scripts/check_real_ap.py --confirm

# 4. 也可从通用入口先试一个点，或改用 --stage calib / ap 各查一遍
python3 scripts/run_experiment.py --mode real --stage rp --repeats 1 --points A --confirm --out data/real_check/A

# 4. 诊断探针的低增益保持与微动
python3 scripts/check_real.py analyze data/real_check/probe
# 诊断 RP 单次走位的跟踪与收敛
python3 scripts/check_real.py analyze data/real_check/rp

# 5. 正式 RP，单独录一个 Motive Take
python3 scripts/run_experiment.py --mode real --stage rp --out data/raw/rp
# 正式标定，另录一个 Take
python3 scripts/run_experiment.py --mode real --stage calib --out data/raw/calib
# 正式 AP，另录一个 Take
python3 scripts/run_experiment.py --mode real --stage ap --out data/raw/ap
```

三支检查脚本默认使用 **50% 增益、50% 规划速度**，可加 `--dry-run`、`--points A B`、`--dwell-s 2.5`、`--estop-file /tmp/h2_arm_stop` 或 `--out`。默认停留 **2.0 s**，临时延长停留会把 1.0 s 取窗移到末尾。输出含 `events.csv`、`joints.csv`、`telemetry.csv` 和 `fk_errors.csv`，分析结果保存在该次日志目录。

**按一次 Ctrl+C、收到一次 SIGTERM 或逐点确认时输入 `q`**，程序先刹停，再按预检路径回到接管前姿态，稳住后平滑释放。**再次按 Ctrl+C** 会中止归位并就地释放。急停文件、反馈或看门狗故障同样触发就地释放。运行前核对脚位、台面、线缆和现场硬件急停。

```bash
# 从操作电脑拉回 PC2 的正式采集日志，再把各 Take 的 Motive CSV 放入对应阶段目录
rsync -a unitree@192.168.203.96:~/h2_arm_accuracy/data/raw/ ./data/raw/
```

## 动捕离线分析

将对齐时间轴的 Motive CSV 保存为各阶段目录的 `mocap.csv`，把测得的四球偏移保存为 `data/raw/offset.yaml`。[数据格式说明](docs/数据格式说明.md)

```bash
# 设置三阶段分析的输出根目录
out=data/results/analysis

# 计算 A/B/C 三点各 20 次的重复定位精度，输出 RP 表和三轴偏差曲线
.venv/bin/python scripts/eval_repeatability.py \
  --mocap data/raw/rp/mocap.csv --events data/raw/rp/events.csv --out "$out/rp"

# 用 K01–K18 标定动捕世界系到胸部基系的变换，并计算留一误差
.venv/bin/python scripts/calibrate_world_to_torso.py \
  --mocap data/raw/calib/mocap.csv --events data/raw/calib/events.csv \
  --joints data/raw/calib/joints.csv --offset data/raw/offset.yaml --out "$out/calib"

# 计算独立 D/E/F 各 20 次的绝对定位精度及点间距误差
.venv/bin/python scripts/eval_accuracy.py \
  --mocap data/raw/ap/mocap.csv --events data/raw/ap/events.csv \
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
