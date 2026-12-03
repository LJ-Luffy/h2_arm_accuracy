# H2 官方模型：基坐标系、右臂参数与连接件偏移说明

本文基于仓库内置的宇树官方标准模型 [`assets/h2_official/H2.urdf`](../assets/h2_official/H2.urdf)（[版本来源与 SHA256](../assets/h2_official/README.md)），用图 + 表讲清 **基坐标系在哪、右臂 7 个关节怎么排、TCP 在手掌的什么位置**，以及拿到 4 球连接件 3D 模型后怎么算出偏移量 `T_tcp_rb`。

---

## 一、图解：基坐标系 `torso_link` 与默认 TCP `right_hand_link`

![H2 正面全身图与基坐标系、右手 TCP 位置](images/h2_front_view_base_and_tcp.png)

![H2 胸部基坐标系与右臂 7 关节示意图](images/h2_base_and_right_arm.png)

1. **基坐标系 `torso_link`（所有测试与目标的基准）**
   - **原点位置**：在机器人 **腰部 pitch 旋转中心**（也就是胸腔模型最底端的中心点 `(0, 0, 0)`）。
   - **坐标轴方向（右手系）**：机器人零位站立时，**`+X` 朝正前方、`+Y` 朝机器人左侧、`+Z` 朝正上方**。
   - 胸部转动时这三根轴随胸部一起转；因此阶段 2 标定出的外参只对当前站姿与胸部朝向成立。

2. **默认末端 TCP `right_hand_link`（右手目标控制点）**
   - **原点位置**：在右手掌后端往前 `12.6 mm` 的掌根基准处（距指尖 `151.5 mm`）。
   - **与手腕的关系**：无论手臂怎么弯曲，`right_hand_link` 相对手腕偏航中心 `right_wrist_yaw_link` 始终固定平移 `(58.24125, 0, -0.17221) mm`，且 **三轴朝向完全一致**。
   - **零位（`q = 0`）位置**：
     - 手腕原点 `right_wrist_yaw_link`：`(252.439, -182.768, 91.515) mm`
     - 默认 TCP `right_hand_link`：`(310.681, -182.768, 91.343) mm`
     - 此时两者三轴均与胸部基坐标系 `torso_link` 完全平行。
   - 如果动作端想以手腕中心为目标点，可在配置和点表中把 `tcp_link` 改为 `right_wrist_yaw_link`（动作端与分析端保持一致即可）。

![右手末端 TCP 局部放大与 T_tcp_rb 偏移示意](images/h2_hand_tcp_closeup.png)

---

## 二、右臂 7 关节参数表（从胸部 `torso_link` 到右手 `right_hand_link`）

- 表中关节全名均为 `right_<简称>_joint`，对应子连杆全名为 `right_<简称>_link`。
- 首行父连杆是 `torso_link`，之后每一行的父连杆都是上一行的子连杆。
- 变换约定：`T_A_B` 把 B 系坐标变到 A 系（列向量 `p_A = R_A_B @ p_B + t_A_B`）；每个关节先乘父系固定偏移 `xyz` 与固定轴欧拉角 `rpy`（`Rz(yaw) Ry(pitch) Rx(roll)`），再绕局部 `axis` 旋转角度 `q`（右手定则）。

| SDK 索引 | 关节简称 | 类型 | 父系 xyz (m) | rpy (rad) | 转轴 | 关节限位 q (rad) | 最大速度 / 力矩 |
| :---: | :--- | :---: | :--- | :--- | :---: | :--- | :---: |
| `22` | `shoulder_pitch` | revolute | `0.0030848, -0.11, 0.36008` | `-0.26914, 0, 0` | `+Y` | `[-2.618, 1.833]` | `21.9 rad/s / 130 N·m` |
| `23` | `shoulder_roll` | revolute | `-0.0032074, -0.059938, -0.039865` | `0.26914, 0, 0` | `+X` | `[-2.494, 0.517]` | `18.7 rad/s / 60 N·m` |
| `24` | `shoulder_yaw` | revolute | `-0.0025601, -0.0036752, -0.10421` | `0, 0, 0` | `+Z` | `[-2.618, 2.618]` | `18.7 rad/s / 60 N·m` |
| `25` | `elbow` | revolute | `0.016655, -0.02211, -0.12792` | `0, 0, 0` | `+Y` | `[-0.986, 3.071]` | `18.7 rad/s / 60 N·m` |
| `26` | `wrist_roll` | revolute | `0.13119, 0.021497, -0.013769` | `0, 0, 0` | `+X` | `[-2.618, 2.618]` | `18.7 rad/s / 60 N·m` |
| `27` | `wrist_pitch` | revolute | `0.079007, -0.031144, 0.00145104` | `0, 0, 0` | `+Y` | `[-0.576, 0.576]` | `37.7 rad/s / 10 N·m` |
| `28` | `wrist_yaw` | revolute | `0.02827, 0.031045, -0.0016247` | `0, 0, 0` | `+Z` | `[-1.22, 1.22]` | `37.7 rad/s / 10 N·m` |
| — | `hand` | fixed | `0.05824125, 0, -0.00017221` | `0, 0, 0` | — | — | — |

> **SDK 反馈对应关系**：在 `unitree_sdk2` 中，订阅 `rt/lowstate`、向 `rt/arm_sdk` 发控制指令；右臂 7 个实测关节角 `q1..q7` 依次取 `motor_state[22]` 到 `motor_state[28]` 的 `.q`（单位 `rad`）。参考 [官方 H2 SDK 示例](https://github.com/unitreerobotics/unitree_sdk2_python/blob/e6cd8afe63fd577c047aaa67111ebf400c433f61/example/h2/high_level/h2_arm_sdk_dds_example.py)。

在项目根目录随时可以运行以下命令核对参数：

```bash
python3 scripts/inspect_h2_model.py
```

---

## 三、胸部与右臂 STL 模型尺寸参考

下表记录了同版本官方 9 个连杆 STL 在**各自 STL 局部坐标系**下的范围与外廓尺寸（单位 **mm**），方便你拿到连接件 3D 模型后在 CAD 软件里和手掌/手腕对齐尺寸。

| 连杆 STL | 局部最小 `[X, Y, Z]` (mm) | 局部最大 `[X, Y, Z]` (mm) | 外廓尺寸 `[长, 宽, 高]` (mm) |
| :--- | :--- | :--- | :--- |
| `torso_link` | `-98.560, -127.523, -12.000` | `97.333, 127.523, 455.001` | `195.893, 255.047, 467.001` |
| `right_shoulder_pitch_link` | `-53.737, -100.027, -79.954` | `50.491, 0.000, 53.897` | `104.228, 100.027, 133.851` |
| `right_shoulder_roll_link` | `-44.167, -44.087, -104.212` | `41.985, 43.002, 44.901` | `86.152, 87.090, 149.113` |
| `right_shoulder_yaw_link` | `-40.181, -41.221, -165.281` | `54.005, 39.232, -2.142` | `94.186, 80.454, 163.139` |
| `right_elbow_link` | `-38.945, -17.713, -50.358` | `129.318, 62.738, 38.903` | `168.263, 80.451, 89.261` |
| `right_wrist_roll_link` | `-0.105, -40.521, -36.928` | `93.018, 40.508, 36.927` | `93.123, 81.029, 73.855` |
| `right_wrist_pitch_link` | `26.023, -4.044, -31.988` | `98.369, 66.083, 30.938` | `72.346, 70.127, 62.926` |
| `right_wrist_yaw_link` | `-34.638, -29.596, -38.276` | `54.533, 29.632, 38.654` | `89.171, 59.228, 76.930` |
| `right_hand_link` | `-12.570, -25.206, -39.364` | `151.480, 60.677, 74.870` | `164.050, 85.882, 114.235` |

- `right_hand_link.stl` 和 `right_wrist_yaw_link.stl` 的网格原点 `(0, 0, 0)` 直接就是各自的连杆原点（在 CAD 里叠合装配时，**不要勾选“自动居中”**，保持原始导入原点即可）。
- 如果本机下载了官方 `meshes/` 目录并想重新测量，运行 `python3 scripts/inspect_h2_model.py --mesh-dir <meshes目录>` 即可。

---

## 四、拿到连接件后怎么算偏移 `T_tcp_rb`

等你拿到 4 球连接件的 3D 模型（STL 或 STEP）后，按这 5 步就能得到给阶段 2 和阶段 3 用的偏移文件：

1. **放好模型并确认尺寸单位**
   - 把连接件 3D 文件放到 `assets/bracket_cad/`；如果是 STEP，先在 CAD 里测出 4 颗球的**球心坐标**（注意是反光球中心，不是底座螺丝孔中心），并导出保留原点的 STL。
   - 运行下面命令检查连接件 STL 外廓尺寸是否符合实物（确认导出单位是 `mm` 还是 `m`）：
     ```bash
     python3 scripts/inspect_h2_model.py --bracket-stl assets/bracket_cad/bracket.stl --bracket-unit mm
     cp config/tcp_marker_offset.yaml data/processed/bracket_assembly.yaml
     ```
2. **填连接件相对手掌的位置 `T_tcp_cad`**
   - 在 CAD 里把手掌（`right_hand_link`）和连接件按真实安装面装配好，读出连接件 CAD 原点在 TCP 系里的坐标 `xyz_m`（换算为米）和姿态 `quat_xyzw`，填到 `data/processed/bracket_assembly.yaml` 的 `T_tcp_cad`。
3. **填 4 颗球在 CAD 和动捕中的对应坐标**
   - 给实物和 CAD 上的 4 颗反光球编一一对应的编号 `m1`~`m4`（强烈建议 4 球做非对称排布并拍照记录编号）。
   - **推荐做法（不改 Motive 默认 Pivot）**：把 `T_cad_rb` 保持为 `null`，在 `markers` 下分别填入每颗球的 CAD 球心 `cad_m` 和动捕刚体系下的实测球心 `rb_m`（如果只导出了世界系球心，用同帧刚体位姿按 `p_rb = R_W_rb.T @ (p_W - t_W_rb)` 算出来并取多帧平均）。
   - **可选做法（已在 Motive 里把 Pivot 手动对齐到 CAD 原点与三轴）**：把 `T_cad_rb` 填为单位阵 `{xyz_m: [0,0,0], quat_xyzw: [0,0,0,1]}`，`markers` 置 `null`。
4. **运行脚本自动算出最终 `T_tcp_rb`**
   ```bash
   python3 scripts/inspect_h2_model.py \
     --offset data/processed/bracket_assembly.yaml \
     --write-offset data/processed/tcp_marker_offset.yaml
   ```
   - 脚本会自动完成 4 球配准、检查球间距/共面/近对称/单位是否异常，并输出拟合残差 `rms_m`、`max_m` 及最终的 `T_tcp_rb`（同时给出 `T_rb_cad` 方便核对 Pivot）。
5. **转腕复核无误后投入使用**
   - 换几个不同手腕朝向复核 4 球实测与预测是否吻合；确认无误后，把 `data/processed/tcp_marker_offset.yaml` 传给阶段 2 和阶段 3 的 `--offset` 即可。
   - **提醒**：只要拆装连接件、换球位或在 Motive 里重设了 Pivot，都需要重新算一次 `T_tcp_rb`。
