# 宇树 H2 站立右手定位精度测试 · OptiTrack

用右臂七关节反馈和末端四球刚体，先测重复到位的散布，再标定动捕世界系与胸部系之间的变换，最后检验独立目标的绝对定位精度。本项目负责离线采样与分析。首次演练只需 Python 3.10+、NumPy、SciPy、Matplotlib 和 PyYAML。

**模型以宇树官方腕部修复版为准。** 仓库内置 `assets/h2_official/H2.urdf`，固定在 `unitreerobotics/unitree_ros` 提交 `2ded279`（2026-11-04）。模型检查、演练和标定默认直接读取这份 URDF，也可显式选择由它导出的运动学 YAML。旧版和部分 vendor 文件的腕 pitch、yaw 原点沿父系 X 各错开 41.013 mm，零位时两处差异抵消，仅弯腕 pitch 0.5 rad 就会产生 **20.30 mm** 的手原点位置差。[官方模型来源和 SHA256](assets/h2_official/README.md) · [逐关节参数、STL 范围与偏移求法](docs/h2_model_and_stl_reference.md)

同一提交的 H2-A 与标准 H2 右臂链一致。H2 Plus 的七个转动关节也一致，固定手端 `right_hand_C_MC` 的 rpy 为 `1.57 0 1.57` rad。换型号时用 `--urdf` 检查实机对应的官方文件，用 `--model` 选择标定模型，并按所选手端重算装配偏移。[型号比较与 YAML 导出](docs/h2_model_and_stl_reference.md#官方型号与腕轴修复)

## 运行三阶段分析

从项目根目录运行。下面先用内置模型生成一组带真值的练习数据。改用实测数据时，替换输入路径与偏移文件即可。演练数据里的关节角和偏移仅供离线计算。

```bash
python3 scripts/inspect_h2_model.py
D=data/raw/demo
R=data/results/demo
python3 scripts/generate_demo_data.py --out "$D"

# 阶段 1：A、B、C 各 20 次；初始点 trial=0 单记
python3 scripts/eval_repeatability.py --mocap "$D/rp/mocap.csv" \
  --events "$D/rp/events.csv" --out "$R/rp"

# 阶段 2：18 个姿态，用实测 q 预测四球原点，再拟合外参
python3 scripts/calibrate_world_to_torso.py --mocap "$D/calib/mocap.csv" \
  --events "$D/calib/events.csv" --joints "$D/calib/joints.csv" \
  --offset "$D/offset.yaml" --out "$R/calib"

# 阶段 3：D、E、F 各 20 次，将观察到的四球位姿还原为胸部系 TCP
python3 scripts/eval_accuracy.py --mocap "$D/ap/mocap.csv" \
  --events "$D/ap/events.csv" --waypoints "$D/waypoints.json" \
  --offset "$D/offset.yaml" --calibration "$R/calib/world_to_torso_calib.yaml" --out "$R/ap"

python3 -m unittest discover -s tests -v
```

### 如何读结果

每次到位默认等待 2.5 s，取随后 1 s 的平均位置，同时用 Markley 法平均有效四元数。三阶段均可用 `--settle-s` 在 2–3 s 之间调整。时间零点与时钟速率须在采集侧对齐。实测 Motive CSV 可用 `--rigid-body H2_Right_4Ball` 明确指定刚体，三个阶段保持同一个定义。

各阶段结果目录还包含 `run_metadata.yaml`，记录输入文件路径与 SHA256、实际选中的刚体、等待和取窗参数。阶段 2 的标定 YAML 另存所用模型路径和 `model_sha256`；直接使用 URDF 时该值校验 URDF，使用运动学 YAML 时校验该 YAML。自动识别出的刚体名也参与阶段 3 的一致性检查。简化 CSV 未提供刚体名时，需在采集记录中确认刚体身份。

| 阶段 | 参考点和算法 | 结果文件 |
|---|---|---|
| 1 · RP | W 系四球刚体原点。每个点单独计算到群心距离 $l_i$，取 $RP=\bar l+3s_l$，标准差分母为 19。另给出 XYZ 峰峰值和后十次相对前十次的群心漂移。刚体原点与 TCP 有偏移时，每次到位的腕姿差异也会影响这一项 RP。 | `rp_summary.csv`、60 行 `rp_visits.csv`、三轴曲线 `rp_deviations.png` |
| 2 · 外参 | 在工作空间内分散采 15–18 个不同姿态。每个窗内逐帧用实测七关节角求 FK，乘安装偏移，再平均预测的胸部系刚体原点，与动捕原点作等尺度 Kabsch 配准。有四元数时可加 `--orientation-weight 0.05` 作位姿联合精修，示例权重为 0.05 m/rad，默认仅拟合位置。留一验证每次去掉一个姿态重拟合，再预测该点。 | `world_to_torso_calib.yaml`、逐点 `calib_residuals.csv`，含拟合与留一的 RMSE、最大误差 |
| 3 · AP | 每个窗内先按逐帧姿态去除安装力臂，再平均 TCP 位置。在胸部系计算 20 次 TCP 群心减指令位置的三轴差、差值绝对量、$AP=\lVert\bar p-p_c\rVert_2$ 及本组三点各自的 RP。有目标和实测姿态时计算旋转夹角。每对点的 $AD_{ab}$ 取实测群心间距减目标间距，同时输出其绝对值。 | `ap_summary.csv`、60 行 `ap_visits.csv`、3 对 `ap_distances.csv`、`ap_errors.png` |

列向量约定为 `T_A_B` 把 B 系坐标变到 A 系。阶段 2 拟合 `T_world_torso`，满足 `T_world_rb ≈ T_world_torso @ FK(q) @ T_tcp_rb`，拟合和留一残差的三轴符号均为世界系的“实测 − 预测”。阶段 3 使用逆向外参，计算 `T_torso_tcp = T_torso_world @ T_world_rb @ inv(T_tcp_rb)`，三轴偏差为胸部系的“实测 − 目标”。有非零安装力臂时，阶段 3 需要动捕姿态。坐标和外参平移用 m，报告误差用 mm，姿态误差用度。

## 到实验室后的接入顺序

1. **布相机并试录。** 用四个交叉视角覆盖实际右手工作区，完成 Wand 标定和 L-Frame 设地面。录一小段转腕，核对四个球的标签、遮挡、世界轴向、长度单位和时间戳。[四相机现场操作指南](docs/optitrack_4cam_guide.md)
2. **拿到连接件 STL/STEP 后。** 保留 CAD 原点，把文件放入 `assets/bracket_cad/`。需重新测量 H2 手掌网格时，给检查脚本传入 `--mesh-dir` 和对应版本的官方 `meshes/` 目录。用手掌安装面和止转特征确定 `T_tcp_cad`，在偏移模板副本中填写 CAD 球心与 Motive 对应球心。执行 `python3 scripts/inspect_h2_model.py --offset 装配.yaml --write-offset 实测偏移.yaml`，用独立姿态复核四球残差及 Pivot 的原点和三根轴，再把实测结果用作阶段 2、3 的 `--offset`。[偏移模板](config/tcp_marker_offset.yaml) · [装配操作步骤](docs/h2_model_and_stl_reference.md)
3. **拿到动作脚本后。** 在同一份点表填入三阶段指令点，AP 的三个目标与前两阶段独立。动作端记录到位事件和 `rt/lowstate` 实测七关节角，按 Take 对齐时间。AP 的理论坐标来自事先保存的指令目标。先用短 Take 跑通读取、窗口和点号检查。[给动作同学的接口](docs/interface_with_arm_motion.md) · [点位模板](config/waypoints_template.json)
4. **从标定转到 AP 时。** 保持相机、刚体定义、站位与胸部朝向一致，两阶段前后用同一姿态复测。单个手部刚体无法分离胸部晃动与手臂误差；若复核偏差超过实验允许范围，恢复站姿并重新标定。用 RP、标定残差及 LOOCV 一起解释 AP。

## 目录

| 路径 | 内容 |
|---|---|
| `config/` | 官方 URDF 的运动学与 STL 尺寸快照、偏移与点位模板、标定结果格式示例 |
| `assets/h2_official/`、`assets/bracket_cad/` | 固定版本官方 H2 URDF、来源说明及待装配的 CAD 文件 |
| `src/h2_accuracy/`、`scripts/` | FK、STL、采样与统计实现，五个命令行入口 |
| `docs/`、`tests/` | 三份现场/模型/对接文档和流水线、几何、解析、命令行回归验证 |
| `data/raw/`、`data/processed/`、`data/results/` | 原始 Take/日志、已核验的偏移等中间数据、分析表图；运行产物由 Git 忽略 |
