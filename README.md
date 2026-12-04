# 宇树 H2 右臂定位精度

本项目用 OptiTrack 测量 H2 右臂在化学实验台工位的重复定位精度（RP）、绝对定位精度（AP）和点间距误差（AD）。24 个目标按双脚固定站姿规划。MuJoCo 可演练完整的 138 次有效到位，也可快速查看 6 个代表点。

## 核心结论与参数速览

### 坐标系与安装

| 项目 | 参数 |
| --- | --- |
| 胸部基系 | `torso_link`，双足零位时离地 **1.162 m**。+X 向前，+Y 向左，+Z 向上。 |
| 右腕 TCP | `right_wrist_yaw_link`，原点为第 7 轴内部轴心，沿局部 +X 到银白端面 **54.53 mm**。 |
| 灵巧手与支架 | Wuji Hand 2.2 保留黑色圆柱颈段直装。四球支架装在手背 `−Y` 侧的中间四孔。 |
| `T_tcp_rb` | 四球刚体系到 TCP 的变换，平移 `[0.031403135147, −0.063188934074, +0.000114429583] m`，旋转 xyzw `[0, 0, 0, 1]`。 |

| 名义球心（TCP 系） | X（mm） | Y（mm） | Z（mm） |
| --- | ---: | ---: | ---: |
| M1 | 43.019857 | −55.699328 | +26.065491 |
| M2 | 9.020176 | −55.668898 | +26.209490 |
| M3 | 42.799623 | −55.699131 | −25.934043 |
| M4 | 30.772885 | −85.688379 | −25.883220 |

新支架采用 **Ø15 mm** 反光球，最短 3D 球心距 **32.311 mm**。支架质量 **17.313 g**，腕壳之外的总负载 **736.421 g**，腕系质心为 `[133.900, −3.443, 6.377] mm`。现场核对实际球径、M1–M4 编号和 Motive 刚体轴向，按新装配的实测球心更新偏移。[安装配置](config/mount_and_markers.yaml) · [模型与装配说明](docs/模型与装配说明.md) · [动捕操作指南](docs/动捕操作指南.md)

### 化学工位、站立与仿真

| 项目 | 结果 |
| --- | --- |
| 24 个 TCP 目标 | 离地 **1.058–1.434 m**。胸部系 X/Y/Z 跨度 **412 / 290 / 376 mm**。 |
| RP/AP 朝向 | 组内最小三维姿态角分别为 **50.1° / 55.9°**。手背仰角分别跨 **37.7° / 44.0°**。 |
| 净空与站立 | 点位最小净空 **29.32 mm**，最小硬限位裕度 **18.17°**。灵巧手增重 20% 时，最大 ΔCoM **16.07 mm**，最小双脚支撑裕度 **65.55 mm**。 |
| 手背与四机视线 | 手背朝右或右上，掌心朝内或朝下。保留的 24 点通过 **384/384** 条视线检查，最大入射角 **53.56°**，最小投影球距 **1.372 倍球径**。1.35 倍门槛对应 **5.25 mm** 等效边缘净隙。 |
| 18 点标定 | 位置条件数 **2.17**，使用由 CAD 和现场 Motive 四球测量提供的安装偏移。 |
| 控制与取窗 | 100 Hz 分轴 PD、重力前馈和稳态积分。每段 Minimum-Jerk 直达，到位后等待 **2.0 s**，再取 **1.0 s** 数据。 |
| MuJoCo 受扰动闭环 | **138/138** 次在 **1.07 s** 内稳定进入 **0.05 mm** 误差带，稳态窗内最大误差 **0.0452 mm**。最高力矩比 **19.34%**。 |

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

1. **分阶段单次检查。** 预检和平滑接管后，右臂移动到 `initial_q`，停稳后以 100 Hz 保持。确认周围安全和动捕就绪，再按回车启动本阶段。每个目标停留 **3 秒**，程序打印 FK 跟踪误差并自动继续。运行结束后保存 `telemetry.csv`、`fk_errors.csv` 和 `real_tuning_report.md`。输出目录已有记录时自动添加时间戳，终端显示本次实际目录。

   ```bash
   # 单次检查 A–C
   python3 scripts/check_real_rp.py
   # 单次检查 K01–K18
   python3 scripts/check_real_calib.py
   # 单次检查 D–F
   python3 scripts/check_real_ap.py
   ```

   加 `--confirm` 可在起始位确认之外再逐点确认。每个目标默认等待 2 秒、取窗 1 秒。

   实机默认规划速度为 50%，右臂位置增益与阻尼独立设置。2026-12-04 的调参对照使用当时的 2 秒停留和到位后 1–2 秒取窗。[实机调参记录](docs/手臂控制与选点说明.md#2026-12-04-实机调参)

2. **分阶段正式采集。** 单次走位和 Motive 球影通过检查后，每阶段各录一个 Take。在 `initial_q` 等待时确认 Motive 已开始录制，再按回车。复测目录同样自动加时间戳，后续离线分析使用终端显示的目录。

   ```bash
   # 正式 RP，各点 20 次
   python3 scripts/run_experiment.py --mode real --stage rp --out data/raw/rp
   # 正式标定，各点一次
   python3 scripts/run_experiment.py --mode real --stage calib --out data/raw/calib
   # 正式 AP，各点 20 次
   python3 scripts/run_experiment.py --mode real --stage ap --out data/raw/ap
   ```

**按一次 Ctrl+C、在确认提示输入 `q` 或终端断开**时，程序刹停并按预检路径回到接管前姿态，稳住后平滑释放。一次 SIGTERM 同样请求安全归位。**再次按 Ctrl+C** 会立即中止归位并原地释放。急停文件、反馈或看门狗故障同样触发原地释放。运行前核对脚位、台面、线缆和现场硬件急停。

<details>
<summary>同步项目和回传日志</summary>

```bash
# 在操作电脑同步代码，保留两端原始数据和缓存
rsync -a --exclude='.git/' --exclude='.venv/' --exclude='__pycache__/' \
  --exclude='data/raw/' --exclude='data/processed/' --exclude='data/results/' --exclude='data/real_check/' \
  --exclude='models/h2/meshes/' --exclude='models/wuji_hand2/cache/' \
  --exclude='models/wuji_hand2/vendor/' ./ unitree@192.168.203.96:~/h2_arm_accuracy/
# 登录 PC2 后进入项目目录执行上面的命令
ssh unitree@192.168.203.96
cd ~/h2_arm_accuracy
# 回到操作电脑拉取日志，把 Motive CSV 放进对应阶段目录
rsync -a unitree@192.168.203.96:~/h2_arm_accuracy/data/raw/ ./data/raw/
```

</details>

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
