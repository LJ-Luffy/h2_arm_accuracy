# H2 + Wuji Hand 2.2：模型、装配与独立物理仿真

阶段 A 已建立可复现的官方模型基线、完整全身 URDF、7 轴/27 轴 MuJoCo 模型和独立数值验证。**软件中的质量与惯量来自官方描述；H2 专用转接件的实际尺寸、质量与电机非理想参数仍需现场测量。** 不应把数值交叉验证当作整机实测精度证明。

![真实 STL 多视角装配核验](images/h2_wuji_hand2_assembly.png)

## 1. 官方来源与版本

| 对象 | 固定来源 |
| --- | --- |
| Wuji 2.2 bare 右手 | [PyPI `wuji-hand2-2-description==2026.11.26`](https://pypi.org/project/wuji-hand2-2-description/2026.11.26/) |
| wheel SHA256 | `29deec087a2462e96efb8c7534cd24e4960454051562f441c34cb726644a563a` |
| 发布仓库 | [wuji-technology/wuji-description，v2026.11.26](https://github.com/wuji-technology/wuji-description/tree/v2026.11.26)，解析提交 `4feaeb69bac8e06325b090abfbb3d784a5a9194a` |
| 右手原文件 | `hand2/hand2_2/body/urdf/right.urdf`、`mjcf/right.xml`、`meshes/right/*.STL` |
| 机械说明 | [官方机械集成](https://docs.wuji.tech/docs/zh/wuji-hand/latest/hardware-integration)；该版本 `hand2/hand2_2/attachment/` 中三张右手/法兰 PDF |
| H2 | [内置基线来源与许可](../assets/h2_official/README.md)，提交 `2ded279cfb3207d410b1ade88303e1a8971b0ac3` |
| H2 原文件 SHA256 | `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571`，原文件字节未改 |

获取脚本先校验固定 wheel SHA256，再校验包内 `manifest.json` 的整体摘要和各文件 SHA256，然后提取模型。**不执行 wheel 中的代码，也不把该资产包安装到系统 Python。** [来源清单](../assets/wuji_hand2/source_manifest.json)、[外部文件锁](../assets/wuji_hand2/external_assets.json)、两份小型原文快照与 MIT [LICENSE](../assets/wuji_hand2/LICENSE) 入库；wheel、网格、机械 PDF 均留在忽略目录。外部文件锁包括同版本 34 个 H2 STL 及 3 张 Wuji 图纸。

官方 MJCF 与 URDF 有不同的小数保留位数，直接拼接原 MJCF 不能保证最高精度的一致性。因此集成 MJCF 统一从**原始高精度 URDF**生成，显式使用 `fullinertia`，不从网格密度反推质量，不使用 `balanceinertia` 修补惯量。原 MJCF 作为独立来源复核：手总质量差约 `1.1e-16 kg`，零位质心各轴差不超过 `2.07e-8 m`。

## 2. 手的质量、尺寸与全部连杆

根连杆是 `r_mount`，已经包含 **69 g** 的官方安装座；`r_wrist` 是掌壳/手掌本体（232.3 g），名称虽然叫 wrist，却不能把它误当成 H2 的腕部电机连杆。两者间的固定关节 `r_wrist_fixed` 是：

```text
xyz = [0.00300045189842331, 0, -0.0284982808511822] m
rpy = [0, 0, 0.0000163383584583942] rad
```

该微小 yaw 已保留。全手共 **33 连杆 = 安装座 + 掌壳 + 20 指节 + 5 触觉垫 + 5 无质量指尖查询帧 + 1 无质量 IMU 帧**，含 20 个可动转动关节。

| 手指 | 四个指节完整名称（均有 `r_` 前缀） | 四节质量 g | 触觉垫质量 g |
| --- | --- | --- | --- |
| 拇指 | `r_thumb_proximal`, `r_thumb_proximal_abd`, `r_thumb_middle`, `r_thumb_distal` | 11 / 33.6 / 38.1 / 5.7 | 6.0 |
| 食指 | `r_index_finger_proximal`, `r_index_finger_proximal_abd`, `r_index_finger_middle`, `r_index_finger_distal` | 11.6 / 33.9 / 21.2 / 4.9 | 2.9 |
| 中指 | `r_middle_finger_proximal`, `r_middle_finger_proximal_abd`, `r_middle_finger_middle`, `r_middle_finger_distal` | 11.6 / 33.9 / 21.2 / 4.9 | 2.9 |
| 无名指 | `r_ring_finger_proximal`, `r_ring_finger_proximal_abd`, `r_ring_finger_middle`, `r_ring_finger_distal` | 11.6 / 33.9 / 21.2 / 4.9 | 2.9 |
| 小指 | `r_pinky_proximal`, `r_pinky_proximal_abd`, `r_pinky_middle`, `r_pinky_distal` | 11.6 / 30.4 / 18.8 / 4.9 | 2.9 |

触觉垫命名为相应 `r_<finger>_tip_sensor_frame`，指尖查询帧为 `r_<finger>_tip`。**官方 README 明确说明触觉垫质量暂定、待实测。** 本项目保留发布值；现场软体、皮肤、线缆及额外支架不自动算入裸模型。官方产品说明的整备质量和约 `180×80×40 mm` 是不同装备/姿态口径，不能拿来替代以下网格实算值。[官方产品介绍](https://docs.wuji.tech/docs/zh/wuji-hand/latest/overview)

全部手指角为零时（拇指外展、四指略呈扇形，不代表五指并拢）：

| 量 | 数值 |
| --- | --- |
| 总质量，含 `r_mount`、触觉垫 | **0.687800 kg** |
| 总质心，`r_mount` 系，m | `[0.00682364599703645, -0.00179199884828216, -0.0917776138143927]` |
| 零位真实 STL 包围盒最小值，mm | `[-60.106149, -29.980918, -209.615899]` |
| 零位真实 STL 包围盒最大值，mm | `[116.861732, 29.980868, -0.000002]` |
| 外廓，沿 mount X/Y/Z，mm | **176.967882 × 59.961786 × 209.615898** |

关于总质心、以 mount 轴表达的等效惯量（kg·m²）：

```text
[[ 0.00174000543483041, -0.000100422524485949, -0.000126341941580011],
 [-0.000100422524485949, 0.00239616256293407, -0.000123248542229181],
 [-0.000126341941580011,-0.000123248542229181, 0.000790740419373388]]
```

[逐连杆惯量摘要](../assets/h2_wuji2/inertial_summary.json) 列出全部 33 连杆各自的质量、局部质心和完整 3×3 惯量（关于质心、轴平行该连杆），以及 20 个关节名。[尺寸摘要](../assets/h2_wuji2/geometry_summary.json) 来自变换后的所有真实 STL 顶点，并非各局部 AABB 的粗略拼接。

## 3. 安装轴向、法兰与厚度

以 H2 的 `right_wrist_yaw_link` 为 W，以 Wuji `r_mount` 为 M，列向量约定为 `p_W = R_W_M p_M + t_W_M`：

| 解剖方向 | Wuji mount 方向 | 装到 H2 后 wrist 方向 |
| --- | --- | --- |
| 手指远离手腕 | **−Z** | **+X**，H2 零位向前 |
| 掌心法向 | **+Y** | **+Y**，H2 零位朝躯干内侧 |
| 拇指/桡侧 | **+X** | **+Z**，H2 零位向上 |
| 朝机械臂的安装面法向 | +Z | −X |

这是从右手 URDF 的拇指/四指布局、正屈曲方向及真实 STL 交叉核对的结果，不是凭文件名猜测的坐标约定。`r_mount.STL` 的臂侧平面在 `z≈0`，手整体位于 `z<0`。装配图中从掌心方向能看到拇指位于上方，侧面能看到掌心朝 +Y；没有负比例镜像，也没有把左右手替换。

[安装配置](../config/wuji_hand2_mount.yaml) 当前采用：

```yaml
flange_offset_m: [0.05824125, 0.0, -0.00017221]
adapter_thickness_m: 0.005  # 现场实测转接件厚度后可改这一行重新生成
adapter_axis_parent: [1.0, 0.0, 0.0]
rpy_rad: [0.0, -1.5707963267948966, 0.0]
```

```text
R_W_M = [[0,0,-1], [0,1,0], [1,0,0]]
t_W_M = flange_offset_m + adapter_thickness_m * adapter_axis_parent
      = [0.06324125, 0, -0.00017221] m
```

**`flange_offset_m` 的默认值是宇树原 `right_hand_joint` 的装配基准，不能宣称是已测得的金属法兰面。** 腕部网格局部 X 范围为 `−34.638047…+54.532677 mm`，其最前顶点至原手装配基准仍差 `3.708573 mm`。当前 mount 原点比网格最前点前移 `8.708573 mm`，并不是“网格边缘 + 5 mm”。若现场测量基准不同，需要同时改 `flange_offset_m`，不要把这个差额悄悄吞进转接件厚度。

已检查版本固定的三张工程图：

- 掌心接口图给出一个 M3×0.5 6H、两个 M4×0.5 6H，及 28.00、5.15 mm 定位参考。这是掌壳接口，不是直接可用于 H2 的孔位坐标表。[官方机械说明](https://docs.wuji.tech/docs/zh/wuji-hand/latest/hardware-integration)
- 右转接座图给出底部四个 M3、有效牙深 6 mm、四孔均布；法兰图给出四个 Ø3.2 通孔，18×18 mm 内孔布局与外侧长孔。[固定版本附件目录](https://github.com/wuji-technology/wuji-description/tree/v2026.11.26/hand2/hand2_2/attachment)
- 附件法兰图确实标注板厚 **5 mm**、连同凸台总厚 **8 mm**。但图纸没有建立这套附件与 H2 腕部之间的装配对应，也没有确认用户所称 **Direct Adapter** 的完整叠加厚度、定位基准或孔位旋转角。不能由“5 mm”推断它一定是 H2 实际需要的转接件。

因此本项目默认 **5 mm 是 H2 侧额外间距的工程假设**，不重复加上模型已有的 69 g 安装座。额外转接件的 `adapter_mass_kg` 默认 **0（未测量，未计入）**，不是声称实际支架无质量。测得质量、质心、关于质心的六分量惯量后可直接填写；脚本把它作为独立 `h2_wuji_adapter` 连杆加入。支架局部轴默认平行 H2 wrist，配置中的质心用 wrist 坐标表达。图中间隙是未建模的定制连接实体，不能据图直接加工。

## 4. 选择末端参考系

| 名称 | 用途 |
| --- | --- |
| `right_wrist_yaw_link` | 首选的右臂控制/IK 基准；不随更换手或额外转接件厚度变化 |
| `r_mount` / `wuji_right_mount` | 同一原点、同一方向；检验安装变换、报告手部负载 |
| `r_wrist` | 官方掌壳坐标系，具有官方固定安装参数 |
| `wuji_right_palm` | 本项目定义的掌心表面 TCP，位于 `r_wrist` 的 `[0, 0.018, -0.040] m`，旋转为零；不是厂家标定点 |

默认 `ArmModel(集成URDF)` 的 tip 是 `r_mount`。推荐显式指定 TCP，动捕 marker 外参必须使用同一个 TCP：

```python
from h2_accuracy.kinematics import ArmModel
arm = ArmModel('assets/h2_wuji2/H2_wuji_hand2.urdf')
T_torso_wrist = arm.fk(q, 'right_wrist_yaw_link')
T_torso_mount = arm.fk(q, 'r_mount')
T_torso_palm = arm.fk(q, 'wuji_right_palm')
tau_hold = arm.gravity_torque(q)  # 7 个值，N·m
```

`gravity_torque(q)` 是静止时抵消重力所需的保持力矩，即 `−Σ J_comᵀ m g`，与零速度时 MuJoCo `qfrc_bias` / 零加速度 `mj_inverse` 同号。若将重力本身施加到电机，符号应相反。计算遍历 URDF 的真实质量/质心，转动轴和关节原点均在 torso 系中表达。`gravity=` 参数也在 torso 系表达；倾斜躯干时传 `R_world_torso.T @ [0,0,-9.81]`。完整手可通过 `finger_q={关节名:角度}` 指定手指姿态。YAML 运动学快照不含惯量，调用该函数会明确报错。

## 5. 两套模型的物理含义

| 文件 | 自由度与用途 |
| --- | --- |
| [`H2_wuji_hand2.urdf`](../assets/h2_wuji2/H2_wuji_hand2.urdf) | 完整全身；原 H2 31 个可动关节 + 20 手指关节；删除原右手及其固定关节 |
| [`H2_wuji_hand2_rigid.urdf`](../assets/h2_wuji2/H2_wuji_hand2_rigid.urdf) | 完整全身；手指零位焊接，手全部质量与惯量准确合并到 `r_mount`，其他手链接保留几何/坐标、无重复质量 |
| [`h2_right_arm_wuji2.xml`](../sim/h2_right_arm_wuji2.xml) | **固定 torso、7 个右臂关节** + 等效刚体手；下一阶段 arm_sdk 控制默认模型 |
| [`h2_right_arm_wuji2_full.xml`](../sim/h2_right_arm_wuji2_full.xml) | 固定 torso、7+20 轴，手指惯量与限位全部来自原 URDF |

两份 URDF 保留原全身关节和惯性参数，纯 H2 基线保持不变。MJCF 按任务要求隔离右臂，不包括双腿、左臂或平衡控制；固定 torso 的质量是 18.532 kg，右臂七连杆加手为 **6.63656205 kg**，所以 MJCF 含固定 torso 总质量 **25.16856205 kg**，这不是整个 H2 的总质量。

合体使用 `I = Σ(R I_i Rᵀ + m_i (‖d_i‖²E − d_i d_iᵀ))`。**手指零位固定时**两模型的手总质量、质心、完整惯量、右臂质量矩阵和重力矩一致；手指真的运动时刚体模型不再等价。完整模型提供手指 motors；用户必须独立控制这 20 轴，不能期望无力矩手指仍自然保持零位。

右臂轴向、原点、COM、惯量及关节范围从 H2 原 URDF 读取。峰值力矩依次为 `130 / 60 / 60 / 60 / 60 / 10 / 10 N·m`。峰值不是连续热力矩；URDF 的速度上限保留在完整 URDF 中，但此模型没有假设未知的电机转矩-转速曲线或热降额。

**碰撞与视觉边界**：默认全模型不引用任何 STL；H2 全身和手使用官方 STL 局部 AABB 作为接触代理。它们不参与质量推断。`--meshes` 换用缓存的真实视觉网格，保留相同碰撞代理及惯性参数；没有将高面数视觉网格误当精确抓握碰撞几何。MJCF 默认禁用机器人自身碰撞，允许与 `contype=2, conaffinity=1` 的外部对象接触（机器人为 `1/2`）。这是自由空间控制的参考环境；不能据此认证自碰撞可达性、皮肤接触或抓握稳定性，后续接触任务需细化几何和自碰撞排除对。

## 6. 独立环境与可复现命令

核心 `h2_accuracy` 不导入 MuJoCo。系统 Python 继续只依赖 numpy/scipy/matplotlib/pyyaml；`h2_sim` 单独提供物理运行时。本次环境为 Python 3.12，MuJoCo 4.1.0，NumPy 1.26.4、SciPy 1.14.1，完整锁见 [requirements-sim.txt](../requirements-sim.txt)。SciPy 1.18.1 的单轴批量欧拉角输入行为与既有测试不兼容，故固定已验证版本，未改动原测试。

从仓库根目录：

```bash
/home/nb2624/.local/bin/uv venv --python 3.12 .venv
/home/nb2624/.local/bin/uv pip install --python .venv/bin/python -r requirements-sim.txt

# 小型官方 URDF 快照已入库；无网络、无网格也能重新构建并运行
.venv/bin/python scripts/build_h2_wuji2_model.py
.venv/bin/python scripts/run_h2_wuji2_sim.py --seconds 5
.venv/bin/python scripts/validate_h2_wuji2.py --samples 100 --output docs/wuji_hand2_validation.json

# 可选：下载+校验官方资产，构建真实网格视觉版，重绘核验图
python3 scripts/fetch_wuji_hand2.py --extras
# 可从校验后的全部 STL 重新生成入库的接触代理尺寸
.venv/bin/python scripts/build_h2_wuji2_model.py --refresh-bounds
.venv/bin/python scripts/build_h2_wuji2_model.py --meshes
.venv/bin/python scripts/render_h2_wuji2_assembly.py
.venv/bin/python scripts/run_h2_wuji2_sim.py --model sim/generated/h2_right_arm_wuji2.xml --viewer
```

`--viewer` 需要本地图形会话/OpenGL；无显示器直接省略它即可，物理加载和步进不依赖图形上下文。网格版 URDF 在 `assets/h2_wuji2/generated/`，XML 在 `sim/generated/`，均使用相对网格路径，可重复生成。下载后网格版全身 URDF 使用所有可用 H2 网格；默认无网格文件始终可独立加载。

**拿到实测厚度后一键更新**：修改 YAML 中标注行，然后执行：

```bash
.venv/bin/python scripts/build_h2_wuji2_model.py && .venv/bin/python scripts/validate_h2_wuji2.py
# 如使用了视觉版与核验图，再运行：
.venv/bin/python scripts/build_h2_wuji2_model.py --meshes
.venv/bin/python scripts/render_h2_wuji2_assembly.py
```

`--config 路径 --output-root 临时目录` 可生成待比较版本，不覆盖当前参数。改变厚度后 mount/palm TCP 随之改变，腕部 TCP 不变；若增加转接件质量，应比较包含它的集成 URDF 与 MJCF，而不是误要求装配总质量仍等于原裸手 0.6878 kg。

## 7. arm_sdk 电机与非理想因素

[独立运行时](../src/h2_sim/runtime.py) 对应宇树 [H2 官方 arm_sdk 示例](https://github.com/unitreerobotics/unitree_sdk2_python/blob/e6cd8afe63fd577c047aaa67111ebf400c433f61/example/h2/high_level/h2_arm_sdk_dds_example.py) 中 `motor_cmd[22:29]` 的 `q/dq/kp/kd/tau` 字段，计算：

```text
tau_motor = clip(kp*(q_des-q_measured) + kd*(dq_des-dq_measured) + tau_ff,
                 -tau_max, +tau_max)
```

MJCF 使用 gear=1 的 torque motors，命令、执行器、关节均有峰值限幅。延时队列存储整条命令（目标、前馈、增益），到期后每个物理步重新根据当前编码器状态算 PD；不会把早先计算的 PD 力矩错误地延时后施加。物理步长默认 1 ms，`step(command)` 可每步提交，或低频提交后用 `step()` 保持最近命令。命令延时必须是步长的整数倍。

[sim_physics.yaml](../config/sim_physics.yaml) 支持 7 轴阻尼、反射电枢惯量、静/动库仑摩擦、Stribeck 速度、位置/速度编码器高斯噪声、可复现随机种子、命令延时、手质量和惯量缩放。静摩擦用 MuJoCo `frictionloss` 约束求解，速度相关阈值为 `f_dynamic+(f_static-f_dynamic) exp(-(v/v_s)^2)`；高阻抗减小静止蠕动，但约束仍有数值正则化，不是理想无限刚度。摩擦、阻尼、电枢惯量的物理意义见 [MuJoCo 官方文档](https://mujoco.readthedocs.io/en/latest/modeling.html)。

所有未知非理想参数默认关闭，默认增益仅用于仿真保持示例。没有对未公布的 H2 摩擦、线缆弹性、电机带宽做“真实参数”宣称。此层不连接 DDS、不模拟固件仲裁/CRC/状态机/索引 31 的接管权重；它是 arm_sdk 字段语义的动力学执行器基础。下一阶段需用实机日志辨识这些参数和通信周期。

## 8. 验证与回归

详细数值保存在 [验证报告](wuji_hand2_validation.json)，随机种子固定为 `20261203`。100 组关节角覆盖关节范围内部，半数样本旋转固定 torso；另外检查随机手指姿态。每次将速度与加速度清零后比较保持重力矩，避免把科氏力或约束力混进 `qfrc_bias`。

| 检查 | 最大误差/结果 |
| --- | --- |
| wrist / mount / palm 等五个帧，FK 位置 | `4.81e-16 m` 量级，门限 `<1e-9 m` |
| FK 旋转矩阵元素 | `<1e-14` |
| 纯 Python 重力矩 vs `qfrc_bias` / `mj_inverse` | `1.43e-14 N·m` 量级，门限 `<1e-6 N·m` |
| 两模型手质量 | `0.6878 kg`，差 `<1e-15 kg` |
| 手质心 | `<1e-15 m` |
| 手完整合体惯量 | `<2e-17 kg·m²` |
| 手指锁定零位的右臂质量矩阵 | `<1e-15` |
| 0.1 秒无驱动力自由下落 | 最大关节位移约 `0.33335 rad` |
| 5 秒重力补偿保持、5000 步 | 误差 `<1e-8 rad`；编译及运行零 MuJoCo 警告 |

测试还包括保持势能梯度的独立有限差分复核、原 H2 参数/字节校验、离线重建数值一致性、安装方向、TCP、厚度/质量变化、27 轴保持、外部碰撞、源 MJCF 与网格版加载、非理想参数及错误输入。不同 NumPy/SciPy 版本在末尾浮点位可能不同，重建测试比较物理数值和 XML 结构，而非要求浮点文本逐字节相同。

```bash
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python3 -m unittest discover -s tests -v
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -v
```

本次系统 Python：**66 项发现，59 项通过，7 项 MuJoCo 测试明确跳过**（含原 50 项全部通过）；隔离环境：**66 项全部通过**。无网格新检出时还会跳过可选的网格缓存测试，默认物理模型检查仍完整运行。

`.venv/`、`assets/wuji_hand2/cache/`、`vendor/`、H2 网格、派生网格版目录均被 Git 忽略。入库的是描述、参数、脚本、测试、来源/数值摘要和约 1 MB 的装配图；不提交 wheel 或 STL。
