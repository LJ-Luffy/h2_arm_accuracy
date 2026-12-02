# H2 胸部、右手坐标系与连接件装配

**模型选择会改变手的位置。** 本机 `H2.urdf` 和 `h2_jt128.urdf` 从骨盆经腰、胸到右手的关节参数相同。`h2_jt128_vendor.urdf` 的腕 pitch 和腕 yaw 关节原点不同。只转腕 pitch 到 0.5 rad、其余关节置零，两个模型预测的手原点相距 **20.30 mm**。阶段 2 和阶段 3 应记录并使用同一经实机核验的模型。默认采用 `H2.urdf`。此处数据来自本机文件和 FK 计算，实际连接件的装配偏移待测。

## 胸部到手的坐标约定

`torso_link` 原点在腰 pitch 关节，右手系，机器人零位时 +X 向前、+Y 向机器人左侧、+Z 向上。胸部运动时三根轴随胸部一起转。在全身模型中，`pelvis → waist_yaw_link → waist_roll_link → torso_link` 三个关节原点的 xyz 分别是 (0,0,90.537)、(0,0,32.5)、(0,0,0) mm，RPY 都为零，转轴依次为 Z、X、Y。测试的 FK 从 `torso_link` 开始；世界系到胸部的外参只对标定时的胸部位姿成立。

`T_A_B` 表示 B 系相对于 A 系的位姿。用列向量，`p_A = R_A_B p_B + t_A_B`。关节表按从父连杆到子连杆排列。xyz 用父系表示，rpy 是固定轴绕 X、Y、Z 的转角，生成的旋转矩阵为 `Rz(yaw) Ry(pitch) Rx(roll)`。先乘关节固定原点变换，再乘绕其局部 axis 的转动，转角遵循右手定则。TCP 默认取 `right_hand_link` 的 (0,0,0)；选择腕原点时使用 `right_wrist_yaw_link`。运动同学给出的目标需采用同一 TCP 及轴向。

## 逐关节参数

表中简称一律加前缀 `right_`，关节名再加后缀 `_joint`，子连杆名加 `_link`。首行父系为 `torso_link`，后续每行的父系为上一行子连杆。限位和速度为 URDF 字段，q 单位 rad，速度单位 rad/s，力矩单位 N·m。

| SDK 索引 | 关节 | 类型 | 父系 xyz (m) | rpy (rad) | 局部轴 | q 范围 (rad) | 速度 / 力矩 |
|---|---|---|---|---|---|---|---|
| 22 | shoulder_pitch | revolute | .0030848, −.11, .36008 | −.26914, 0, 0 | +Y | [−2.618, 1.833] | 21.9 / 130 |
| 23 | shoulder_roll | revolute | −.0032074, −.059938, −.039865 | .26914, 0, 0 | +X | [−2.494, .517] | 18.7 / 60 |
| 24 | shoulder_yaw | revolute | −.0025601, −.0036752, −.10421 | 0, 0, 0 | +Z | [−2.618, 2.618] | 18.7 / 60 |
| 25 | elbow | revolute | .016655, −.02211, −.12792 | 0, 0, 0 | +Y | [−.986, 3.071] | 18.7 / 60 |
| 26 | wrist_roll | revolute | .13119, .021497, −.013769 | 0, 0, 0 | +X | [−2.618, 2.618] | 18.7 / 60 |
| 27 | wrist_pitch | revolute | .079007, −.031144, .00145104 | 0, 0, 0 | +Y | [−.576, .576] | 37.7 / 10 |
| 28 | wrist_yaw | revolute | .02827, .031045, −.0016247 | 0, 0, 0 | +Z | [−1.22, 1.22] | 37.7 / 10 |
| — | hand | fixed | .05824125, 0, −.00017221 | 0, 0, 0 | — | — | — |

零位腕 yaw 原点在胸部系为 (252.43930, −182.76763, 91.51515) mm，手原点为 (310.68055, −182.76763, 91.34294) mm，两者此时均与胸部三轴平行。任意关节姿态下，手系相对腕 yaw 始终平移 (58.24125, 0, −0.17221) mm、相对旋转为单位阵。

本机索引已对照 `/home/nb2624/h2_nav/config/robot_models.yaml` 和 SDK 的 `third_party/unitree_sdk2_python/example/h2/high_level/h2_arm_sdk_dds_example.py`。后者订阅 `rt/lowstate`、向 `rt/arm_sdk` 发布指令。分析取反馈 `motor_state[22:29]` 中各项的 `q`。本机 `src/h2_nav/robot/unitree_joint_state_bridge.py` 也使用配置索引，它有反馈超时和静态模型模式，采集时须核实反馈来源。

## 三份 URDF 的差异

对 `pelvis → right_hand_link` 逐节比对 parent、child、type、xyz、rpy、axis 和 limits。本机两个腕关节的差异如下，数值均在各自父连杆系，单位 mm。

| 原点 | H2 / h2_jt128 | h2_jt128_vendor |
|---|---|---|
| right_wrist_pitch_joint | 79.007, −31.144, 1.45104 | 37.994, −31.144, 0.45104 |
| right_wrist_yaw_joint | 28.270, 31.045, −1.62470 | 69.283, 31.045, −0.62470 |
| right_wrist_pitch_link 的 visual 原点 | −41.013, 0, −1 | 0, 0, 0 |

两处关节平移差在腕 pitch 为零时互相抵消，检验模型时要取不同腕 pitch 姿态。上述演算例中默认模型手原点为 (299.229, −182.768, 50.087) mm，vendor 为 (294.687, −182.768, 30.302) mm。vendor 的 wrist_pitch 惯性原点也随之变化，并且没有 `imu_in_torso` 固定分支。FK 只使用关节坐标系。

在本项目根目录执行以下命令复核。分析 API 的 `ArmModel(path)` 接受原始 URDF 或提取后的 YAML。给两份模型相同的关节反馈、独立的检查姿态和同一装配变换，比较留出点误差再确定实机型号。

```bash
python3 scripts/inspect_h2_model.py --compare
python3 scripts/inspect_h2_model.py \
  --urdf /home/nb2624/h2_nav/src/h2_description/urdf/h2_jt128_vendor.urdf \
  --write-config data/processed/vendor_kinematics.yaml
```

## 右臂 STL 局部范围

按 STL 原生顶点逐轴求最小、最大和差值。以下向量均为 X、Y、Z，**单位 mm，数值属于各自 STL 局部系**。配置中另存了米制全精度结果、三角形数和按各面面积加权的表面质心。惯性质量中心由 URDF 的 inertial 指定。STL 本身只存三角面，单位从装配与 URDF mesh scale 确认。

| 网格 | 局部最小 | 局部最大 | 尺寸 |
|---|---|---|---|
| torso_link | -98.560, -127.523, -12.000 | 97.333, 127.523, 455.001 | 195.893, 255.047, 467.001 |
| right_shoulder_pitch_link | -53.737, -100.027, -79.954 | 50.491, 0.000, 53.897 | 104.228, 100.027, 133.851 |
| right_shoulder_roll_link | -44.167, -44.087, -104.212 | 41.985, 43.002, 44.901 | 86.152, 87.090, 149.113 |
| right_shoulder_yaw_link | -40.181, -41.221, -165.281 | 54.005, 39.232, -2.142 | 94.186, 80.454, 163.139 |
| right_elbow_link | -38.945, -17.713, -50.358 | 129.318, 62.738, 38.903 | 168.263, 80.451, 89.261 |
| right_wrist_roll_link | -0.105, -40.521, -36.928 | 93.018, 40.508, 36.927 | 93.123, 81.029, 73.855 |
| right_wrist_pitch_link | 26.023, -4.044, -31.988 | 98.369, 66.083, 30.938 | 72.346, 70.127, 62.926 |
| right_wrist_yaw_link | -34.638, -29.596, -38.276 | 54.533, 29.632, 38.654 | 89.171, 59.228, 76.930 |
| right_hand_link | -12.570, -25.206, -39.364 | 151.480, 60.677, 74.870 | 164.050, 85.882, 114.235 |

`H2.urdf` 在这 9 个 visual 上均使用单位比例、零旋转。除上述 wrist pitch 网格外，另外 8 个 STL 的 (0,0,0) 均与各自 link 原点重合。手掌 CAD 叠合时要保留导入原点；若软件自动居中，另存原始系到居中系的变换。手掌和腕 yaw 的表面质心分别为 (73.635, 7.232, 6.640) 和 (17.205, −0.014, 0.246) mm。用安装面、孔与止转特征恢复装配关系，单靠外廓尺寸不能确定安装位姿。

## 拿到连接件后怎样求偏移

1. 将原始 STL/STEP 放到 `assets/bracket_cad/`。在 CAD 中核实原生单位，记录连接件原点和三根轴。STEP 可在 CAD 中测量球面中心、装配基准并导出保留原点的 STL。用下面命令核对 STL 尺寸，注意选择导出时的单位。

   ```bash
   python3 scripts/inspect_h2_model.py --bracket-stl assets/bracket_cad/bracket.stl --bracket-unit mm
   cp config/tcp_marker_offset.yaml data/processed/bracket_assembly.yaml
   ```

2. 加载手掌网格、核对安装面法向及止转方向，并将连接件放到实际装配的位置。以选定 TCP 为参考，读出 CAD 原点的 xyz 和 CAD 三轴的朝向，填写 `T_tcp_cad`。旋转矩阵的三列是 CAD 的 +X、+Y、+Z 在 TCP 系中的方向。配置要求米和单位四元数 (x,y,z,w)。把四个实际球与 CAD 球面一一编号，测**球心**，不取球面顶端或安装孔中心。几何设计与实物的加工、装配差异会直接进入 TCP 偏移。
3. 在 Motive 创建、命名刚体，保留一次完整的定义并记录版本。若软件中的 pivot 与 CAD 原点、三根轴都已对齐且经过球心复核，填入 `T_cad_rb` 的单位变换并设 `markers: null`。若已知 CAD 到 RB 的相对姿态和偏移，也可以直接填写相应数值。
4. 保留 Motive 原有 pivot 时，将 `T_cad_rb` 保持为 null。为每个球填写 CAD 系 `cad_m` 和同一个球在刚体系下的 `rb_m`。若只有世界系球心，取同帧刚体位姿 (R,t) 计算 `p_rb = R.T @ (p_world - t)`；可在多个清晰静止帧内取均值。先比对六条球心距以核实单位、球号及镜像问题。使用非对称布局，给球号标注实物照片。
5. 执行下方命令。程序在球对模式下计算适当旋转（行列式 +1）、位移和每球拟合残差，再输出 `T_tcp_rb = T_tcp_cad @ T_cad_rb`。输出的 `marker_fit` 给出两个方向的 4×4 矩阵 `T_cad_rb` 和 `T_rb_cad`（平移为米），以及球心配准的米制 RMS 与最大值。要在原刚体系内定位 CAD 原点，读取 `T_rb_cad` 最右列的前三个数；前三列给出 CAD 轴的方向。异常时先查球号、单位和安装方向。结果与输入装配文件分开保存。

   ```bash
   python3 scripts/inspect_h2_model.py --offset data/processed/bracket_assembly.yaml \
     --write-offset data/processed/tcp_marker_offset.yaml
   ```

6. 用另一段实测刚体位姿和球心，逐球比较预测和观测，转动手腕复查原点、轴向和偏移随姿态的表现。球心拟合仅检查四球几何和两系关系，还需借助已知安装基准检查 `T_tcp_cad`。更换装配、重建刚体或改变 pivot 后重新核验偏移，再做外参标定。阶段 2 用 `T_torso_rb = FK(q) @ T_tcp_rb`；有完整观测位姿时可用 `T_W_tcp = T_W_rb @ inverse(T_tcp_rb)` 恢复 TCP。
