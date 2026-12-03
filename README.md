# 宇树 H2 站立右手定位精度测试（OptiTrack）

> **阶段 A：H2 + Wuji Hand 2.2 物理仿真** 已提供完整/刚体手模型、隔离 MuJoCo 环境与 FK/重力矩交叉验证。入口见 [装配与仿真指南](docs/wuji_hand2_integration.md)，原纯 H2 离线分析流程保持兼容。

本项目用于完成 **宇树 H2 人形机器人站立状态下右手（右臂 7 关节）的定位精度离线评估**，基于 4 台 OptiTrack 动捕相机，覆盖三阶段实验流程：

1. **阶段 1（重复定位精度 RP）**：A / B / C 三点各跑 20 次，测右手反复去同一个点稳不稳。
2. **阶段 2（外参标定）**：采集 15–18 个不同手臂姿态，求出「动捕世界系」到「H2 胸部基坐标系」的刚体变换。
3. **阶段 3（绝对定位精度 AP）**：新选 D / E / F 三点各跑 20 次，算出右手实际位置相对理论目标的偏差。

本项目默认使用内置的宇树官方模型 [`assets/h2_official/H2.urdf`](assets/h2_official/H2.urdf)（[来源与校验](assets/h2_official/README.md)），运行仅需 Python 3.10+、`numpy`、`scipy`、`matplotlib`、`pyyaml`。

![坐标系关系与三阶段工作流总览](docs/images/workflow_frames_overview.png)

---

## 一、先看图：基坐标系和 TCP 到底在哪？

整个项目基于官方 `H2.urdf` 的右臂运动学链，你只需要记住 **两个坐标系原点** 和 **一个偏移量**：

1. **基坐标系（`torso_link`）在哪？**
   - 原点在 **腰部 pitch 旋转中心**（也就是机器人胸腔最底端的中心点 `(0, 0, 0)`）。
   - 零位朝向（右手系）：**`+X` 朝正前方、`+Y` 朝机器人左侧、`+Z` 朝正上方**。
   - 右臂正运动学（FK）和阶段 3 的目标坐标，全都以这个胸部坐标系为基准。
2. **默认末端 TCP（`right_hand_link`）在哪？**
   - 在右手掌根部基准处（距手掌最后端 `12.6 mm`，距指尖 `151.5 mm`），零位坐标为 `(310.7, -182.8, 91.3) mm`，三轴方向与胸部完全平行（`+X` 指向指尖方向、`+Y` 朝掌心/左侧、`+Z` 向上）。
   - 它与手腕偏航中心（`right_wrist_yaw_link`）之间是刚性固定关系：任意姿态下，TCP 始终在手腕原点沿 `+X` 前方 `58.24 mm`、`Z` 方向 `-0.17 mm` 处，方向完全一致。
3. **连接件偏移（`T_tcp_rb`）是什么？**
   - 动捕相机跟踪的是装在右手上的 **4 球刚体原点（RB / Pivot）**，而不是手掌里的 TCP。
   - `T_tcp_rb` 就是「从右手 TCP 原点指向 4 球刚体原点」的固定位置 + 朝向差。后续拿到连接件 3D 模型后填进配置文件即可由脚本自动算出。

![H2 正面全身图与基坐标系、右手 TCP 位置](docs/images/h2_front_view_base_and_tcp.png)

![H2 胸部基坐标系与右臂 7 关节示意图](docs/images/h2_base_and_right_arm.png)

![右手末端 TCP 局部放大与 T_tcp_rb 偏移示意](docs/images/h2_hand_tcp_closeup.png)

> 更详细的 7 关节参数、SDK 索引（`22–28`）、手掌 STL 尺寸以及拿到连接件 3D 模型后怎么算偏移，见 [docs/h2_model_and_stl_reference.md](docs/h2_model_and_stl_reference.md)。

---

## 二、目录结构与各文件夹用途

```text
h2_arm_accuracy/
├── README.md                          # 本说明文档
├── assets/                            # 3D 模型与官方 URDF 存放处
│   ├── h2_official/                   # [内置只读] 宇树官方 H2.urdf、许可证与校验信息
│   └── bracket_cad/                   # [你来放文件] 后续把 4 球连接件的 STL/STEP 放这里
├── config/                            # 配置文件与模板
│   ├── h2_right_arm_kinematics.yaml   # [内置参考] 从官方 H2.urdf 提取的右臂参数与 STL 尺寸
│   ├── tcp_marker_offset.yaml         # [复制后填写] 右手 TCP → 4 球刚体偏移 T_tcp_rb 模板
│   ├── waypoints_template.json        # [复制后填写] 给动作同学对接的 3 阶段点位表模板
│   └── world_to_torso_calib.example.yaml # [格式示例] 阶段 2 外参标定输出文件的字段示例
├── data/                              # 实验数据目录（实际数据已被 .gitignore 忽略，不入 Git）
│   ├── raw/                           # [你来放文件] 现场录制的原始 CSV（mocap/events/joints）
│   ├── processed/                     # [中间产物] 填好的偏移配置、算出的实测 T_tcp_rb 等
│   └── results/                       # [自动生成] 三阶段分析输出的 CSV 表格、标定 YAML 和曲线图
├── scripts/                           # [命令行入口] 日常运行直接调这 5 个脚本
│   ├── inspect_h2_model.py            # 查看 H2 右臂参数、测连接件 STL 尺寸、算 T_tcp_rb
│   ├── generate_demo_data.py          # 生成一套模拟数据，供本地 5 分钟演练跑通流程
│   ├── eval_repeatability.py          # 阶段 1 入口：计算 3×20 重复定位精度（RP）
│   ├── calibrate_world_to_torso.py    # 阶段 2 入口：用 15~18 组姿态标定世界系↔胸部外参
│   ├── eval_accuracy.py               # 阶段 3 入口：计算 3×20 绝对定位精度（AP）与点间距（AD）
│   └── _analysis_cli.py               # 三个阶段入口共用的命令行参数和元数据辅助模块
├── src/h2_accuracy/                   # [核心源码] 二次开发主要改这里
│   ├── kinematics.py                  # URDF 读取、右臂 7 关节 FK、4 球刚体配准求偏移
│   ├── stl_utils.py                   # 纯 Python 读取二进制/ASCII STL 尺寸与质心
│   ├── io_utils.py                    # 读取 Motive CSV / 简化 CSV / 关节与事件日志、时间窗平均
│   ├── repeatability.py               # 阶段 1 算法（RP = mean(l) + 3s、峰峰值、前后漂移、画图）
│   ├── calibration.py                 # 阶段 2 算法（Kabsch / 位姿联合精修 + 留一交叉验证 LOOCV）
│   └── accuracy.py                    # 阶段 3 算法（去力臂还原 TCP、AP / AD / RP 计算、画图）
├── docs/                              # 专题文档与配图
│   ├── images/                        # 坐标系与工作流示意图
│   ├── h2_model_and_stl_reference.md  # H2 关节参数表、手掌尺寸、连接件偏移计算步骤
│   ├── optitrack_4cam_guide.md        # 4 台 OptiTrack 相机新手现场操作指南
│   └── interface_with_arm_motion.md   # 给写手臂动作的同学看的数据对接格式
└── tests/                             # [自动化测试] 改完代码跑测试确认没改坏（共 50 项）
```

---

## 三、怎么使用

### 1. 本地先演练一遍（不需要机器人和动捕）

在项目根目录直接复制运行下面命令，5 秒内即可用模拟数据把全套三阶段流程跑通，结果会生成在 `data/results/demo/`：

```bash
cd /home/nb2624/h2_arm_accuracy

# 0) 查看内置官方 H2 右臂关节参数与零位 TCP 坐标
python3 scripts/inspect_h2_model.py

# 1) 生成一套模拟测试数据到 data/raw/demo
D=data/raw/demo
R=data/results/demo
python3 scripts/generate_demo_data.py --out "$D"

# 2) 阶段 1：重复定位精度 RP（A/B/C 各 20 次）
python3 scripts/eval_repeatability.py \
  --mocap "$D/rp/mocap.csv" --events "$D/rp/events.csv" --out "$R/rp"

# 3) 阶段 2：世界系 ↔ 胸部基系标定（18 个分散姿态）
python3 scripts/calibrate_world_to_torso.py \
  --mocap "$D/calib/mocap.csv" --events "$D/calib/events.csv" \
  --joints "$D/calib/joints.csv" --offset "$D/offset.yaml" --out "$R/calib"

# 4) 阶段 3：绝对定位精度 AP（D/E/F 独立 3 点各 20 次）
python3 scripts/eval_accuracy.py \
  --mocap "$D/ap/mocap.csv" --events "$D/ap/events.csv" \
  --waypoints "$D/waypoints.json" --offset "$D/offset.yaml" \
  --calibration "$R/calib/world_to_torso_calib.yaml" --out "$R/ap"
```

### 2. 去实验室做真实实验（按顺序 4 步走）

1. **架设并标定 4 台 OptiTrack 相机**
   - 照着 [docs/optitrack_4cam_guide.md](docs/optitrack_4cam_guide.md) 摆放 4 台相机、挥棒标定、用 L-Frame 定世界原点、建立 4 球刚体（建议命名为 `H2_Right_4Ball`）。
2. **拿到 4 球连接件 3D 模型后，算一次 `T_tcp_rb`**
   - 把连接件模型放进 `assets/bracket_cad/`，复制 `config/tcp_marker_offset.yaml` 到 `data/processed/bracket_assembly.yaml`，填入连接件相对手掌的安装位置和 4 颗球的球心坐标，运行：
     ```bash
     python3 scripts/inspect_h2_model.py \
       --offset data/processed/bracket_assembly.yaml \
       --write-offset data/processed/tcp_marker_offset.yaml
     ```
   - 详细步骤见 [docs/h2_model_and_stl_reference.md#四拿到连接件后怎么算偏移-t_tcp_rb](docs/h2_model_and_stl_reference.md#四拿到连接件后怎么算偏移-t_tcp_rb)。
3. **和写手臂动作的同学对接数据格式**
   - 把 [docs/interface_with_arm_motion.md](docs/interface_with_arm_motion.md) 和 [config/waypoints_template.json](config/waypoints_template.json) 发给同学。
   - 动作程序只需按约定保存 `waypoints.json`、到位时刻 `events.csv` 和 `rt/lowstate` 右臂 7 关节反馈 `joints.csv`（索引 `22–28`）；动捕端导出 Motive CSV（推荐勾选表头、World、Quaternion、Meters）。
4. **把实测文件放到 `data/raw/<实验日期>/`，跑上面 3 条分析命令**
   - 实测 Motive CSV 如含多个刚体，加上 `--rigid-body H2_Right_4Ball`。
   - 每次到位默认等待 `2.5 s` 后取接下来 `1.0 s` 均值，可用 `--settle-s` 在 `2.0–3.0 s` 间调整。
   - 阶段 2 如果想连同刚体姿态一起参与精修，可加 `--orientation-weight 0.05`（默认仅用位置拟合）。
   - **重要**：阶段 2 标定完成后到阶段 3 测完之前，**不要动相机位置，也不要让机器人移动站位或转腰**。

### 3. 输出结果看什么？

| 阶段 | 输出目录中的主要文件 | 重点看哪些指标 |
| :--- | :--- | :--- |
| **阶段 1 · RP** | `rp_summary.csv`、`rp_visits.csv`、`rp_deviations.png` | `rp_mm`（$RP = \bar{l} + 3s_l$）、三轴峰峰值 `range_*_mm`、前后 10 次漂移 `drift_norm_mm` |
| **阶段 2 · 标定** | `world_to_torso_calib.yaml`、`calib_residuals.csv` | 拟合 `rmse_mm` / `max_error_mm`、留一交叉验证 `loocv_rmse_mm` / `loocv_max_error_mm` |
| **阶段 3 · AP** | `ap_summary.csv`、`ap_visits.csv`、`ap_distances.csv`、`ap_errors.png` | `ap_mm`（3D 绝对误差）、三轴偏差 `dx/dy/dz_mm`（实测 − 目标）、本组 `rp_mm`、点间距误差 `ad_mm` |

此外，每个阶段的输出目录都会自动生成 `run_metadata.yaml`，记录本次用到的全部输入路径、文件 SHA256、刚体名与时间窗参数，方便事后复盘追溯。

---

## 四、怎么开发与扩展

### 1. 代码模块分工（想改什么直接去对应文件）

- **改运动学 / 换 TCP 连杆 / 改 4 球配准**：看 [`src/h2_accuracy/kinematics.py`](src/h2_accuracy/kinematics.py)
  - 坐标变换统一采用列向量约定：`T_A_B` 把 B 系坐标变到 A 系（`p_A = R_A_B @ p_B + t_A_B`），内部长度全用 **米（m）**，输出报表才换算成 **毫米（mm）** 和 **度（deg）**。
  - 想把 TCP 从默认 `right_hand_link` 换成手腕中心 `right_wrist_yaw_link`：只需在偏移 YAML 和 `waypoints.json` 里把 `tcp_link` 改成 `right_wrist_yaw_link` 即可，不用改代码。
- **改 Motive CSV 或 ROS 2 / VRPN 数据读取**：看 [`src/h2_accuracy/io_utils.py`](src/h2_accuracy/io_utils.py)
  - `read_mocap()` 已同时支持 Motive 多行表头 Take CSV 和简化单刚体 CSV；如需直接接入新的采集日志格式，在这里加解析函数即可。
- **改评估指标、统计公式或出图样式**：
  - 阶段 1 RP 与画图：[`src/h2_accuracy/repeatability.py`](src/h2_accuracy/repeatability.py)
  - 阶段 2 外参求解与 LOOCV：[`src/h2_accuracy/calibration.py`](src/h2_accuracy/calibration.py)
  - 阶段 3 AP / AD 计算：[`src/h2_accuracy/accuracy.py`](src/h2_accuracy/accuracy.py)
- **新增命令行参数或脚本入口**：看 [`scripts/`](scripts/) 下的各入口脚本及 [`scripts/_analysis_cli.py`](scripts/_analysis_cli.py)。

### 2. 开发调试与回归测试

不需要安装 editable 包，所有脚本和测试都会自动把 `src/` 加入导入路径。每次修改代码后，在项目根目录执行：

```bash
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python3 -m unittest discover -s tests -v
```

当前仓库包含 **50 项自动化测试**（涵盖 FK 与几何回归、Motive/STL 解析回归、CLI 端到端与跨机隔离测试），全部绿灯即可放心提交。
