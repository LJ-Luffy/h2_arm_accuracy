# H2 胸部、右手坐标系与连接件装配

本项目的标准 H2 链取自 `assets/h2_official/H2.urdf`。它对应宇树官方提交 `2ded279cfb3207d410b1ade88303e1a8971b0ac3`（2026-11-04），文件 SHA256 为 `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571`。下表中的 FK 和标准手掌安装面参考均使用这个版本。**旧腕轴模型在腕 pitch 为 0.5 rad 时会让手原点偏离 20.30 mm。** [官方 H2.urdf 固定版本](https://github.com/unitreerobotics/unitree_ros/blob/2ded279cfb3207d410b1ade88303e1a8971b0ac3/robots/h2_description/H2.urdf)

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

SDK 订阅 `rt/lowstate`，向 `rt/arm_sdk` 发布指令。采集端依次记录 `motor_state[22]` 至 `motor_state[28]` 各项的实测 `q`。SDK 电机索引可与宇树 H2 示例中 `H2JointIndex` 的命名逐项核对。[官方 SDK 示例](https://github.com/unitreerobotics/unitree_sdk2_python/blob/e6cd8afe63fd577c047aaa67111ebf400c433f61/example/h2/high_level/h2_arm_sdk_dds_example.py)

## 官方型号与腕轴修复

下表比较标准 H2 和已核查的旧腕轴版本，坐标均相对各自父系，单位 mm。此前核查过的 `h2_jt128.urdf` 在骨盆—腰—胸—右手这一条链与官方 H2 一致，`h2_jt128_vendor.urdf` 采用表中旧值。[官方腕轴修复提交](https://github.com/unitreerobotics/unitree_ros/commit/2ded279cfb3207d410b1ade88303e1a8971b0ac3)

| 原点 | 官方 H2 修复版 | 旧版及部分 vendor URDF |
|---|---|---|
| right_wrist_pitch_joint | 79.007, −31.144, 1.45104 | 37.994, −31.144, 0.45104 |
| right_wrist_yaw_joint | 28.270, 31.045, −1.62470 | 69.283, 31.045, −0.62470 |
| right_wrist_pitch_link 的 visual 原点 | −41.013, 0, −1 | 0, 0, 0 |

腕 pitch 为零时，两处关节平移差互相抵消。单独将腕 pitch 转到 0.5 rad，其余关节置零，修复版预测的手原点为 (299.229, −182.768, 50.087) mm，旧版为 (294.687, −182.768, 30.302) mm。

同一官方提交中的 H2-A 从 `torso_link` 到 `right_hand_link` 全链参数与 H2 一致。H2 Plus 的七个右臂转动关节与 H2 一致，`right_hand_joint` 仍平移 (58.24125, 0, −0.17221) mm，但子连杆为 `right_hand_C_MC`，固定旋转 rpy 为 (1.57, 0, 1.57) rad。换成灵巧手时要重新对照 CAD 的安装面和坐标轴，并更新点表及偏移文件的 `tcp_link`。仅比较手原点的位置看不出这项轴向差异。[官方 H2-A](https://github.com/unitreerobotics/unitree_ros/blob/2ded279cfb3207d410b1ade88303e1a8971b0ac3/robots/h2_description/H2-A.urdf) · [官方 H2 Plus](https://github.com/unitreerobotics/unitree_ros/blob/2ded279cfb3207d410b1ade88303e1a8971b0ac3/robots/h2_plus/H2_Plus.urdf)

在项目根目录可直接复核默认文件，并写一份用于本次实验的 FK 配置。

```bash
sha256sum assets/h2_official/H2.urdf
python3 scripts/inspect_h2_model.py --urdf assets/h2_official/H2.urdf \
  --write-config data/processed/arm_model.yaml
```

核查其它型号时，将上例 `--urdf` 的值换成已下载的官方 URDF 路径。要与多个版本逐个比较，可在检查命令末尾加 `--compare`，依次列出一个或多个待比较 URDF 路径。检查输出包括关节字段和腕 pitch 取 0.5 rad 时的手原点距离差。阶段 2 可直接用该型号 URDF，或传入 `--model data/processed/arm_model.yaml`。动作端为 AP 生成目标时采用同一模型与 TCP。

## 右臂 STL 局部范围

下表保留了与内置 H2 同一官方提交的九个 STL 的测量结果。拿到该版本配套网格后，给检查命令加 `--mesh-dir` 和实际的 `meshes/` 目录路径即可重测。仅使用仓库内文件时，检查脚本跳过 STL 读取，仍可提取关节和计算 FK。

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
5. 执行下方命令。程序在球对模式下计算适当旋转（行列式 +1）、位移和每球拟合残差，再输出 `T_tcp_rb = T_tcp_cad @ T_cad_rb`。输出的 `marker_fit` 给出两个方向的 4×4 矩阵 `T_cad_rb` 和 `T_rb_cad`（平移为米），以及球心配准的米制 RMS 与最大值。另有两组中心化球心的 `singular_values_m`、六条对应边长比的中位数 `scale_ratio_cad_to_rb`、最大边长差 `pair_distance_max_error_m`、`near_symmetric` 与 `warnings`。共线或近共线会拒绝；共面、近对称、边长和尺度异常会提示核对。**共面但不共线的已知球号仍可求适当旋转；对称布局仅凭拟合误差不能排除错号。** 这些提示是输入诊断，不能替代实验容差验收。要在原刚体系内定位 CAD 原点，读取 `T_rb_cad` 最右列的前三个数；前三列给出 CAD 轴的方向。异常时先查球号、单位和安装方向。结果与输入装配文件分开保存。

   ```bash
   python3 scripts/inspect_h2_model.py --offset data/processed/bracket_assembly.yaml \
     --write-offset data/processed/tcp_marker_offset.yaml
   ```

6. 用另一段实测刚体位姿和球心，逐球比较预测和观测，转动手腕复查原点、轴向和偏移随姿态的表现。球心拟合仅检查四球几何和两系关系，还需借助已知安装基准检查 `T_tcp_cad`。更换装配、重建刚体或改变 pivot 后重新核验偏移，再做外参标定。阶段 2 用 `T_torso_rb = FK(q) @ T_tcp_rb`；有完整观测位姿时可用 `T_W_tcp = T_W_rb @ inverse(T_tcp_rb)` 恢复 TCP。
