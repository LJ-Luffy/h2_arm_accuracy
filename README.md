# 宇树 H2 + Wuji Hand 2 右臂定位精度测试与控制（OptiTrack）

本项目用于 **宇树 H2（搭载舞肌 Wuji Hand 2.2 灵巧手）站立右手操作定位精度评估**，涵盖从 **官方模型装配 → 右臂精密 IK 与 `arm_sdk` 控制器 → MuJoCo 严苛仿真调参 → 科学选点 → OptiTrack 三阶段离线精度分析** 的完整工程闭环。

![坐标系关系与三阶段工作流总览](docs/images/workflow_frames_overview.png)

---

## 一、先看图：坐标系、灵巧手装配、控制器效果与三阶段选点

### 1. 基坐标系与 TCP 在哪？
- **基坐标系（`torso_link`）**：原点在机器人**腰部 pitch 旋转中心**（胸腔底部中心 `(0, 0, 0)`），零位时 `+X` 向前、`+Y` 向左、`+Z` 向上。
- **右臂控制与评估默认 TCP（`right_wrist_yaw_link`）**：第 7 关节（手腕偏航）输出中心，直接对应 H2 手腕末端安装基准，不受未实测转接件厚度干扰（也支持按需切换为 `r_mount` 或掌心 `wuji_right_palm`）。

![H2 正面全身图与基坐标系、右手位置](docs/images/h2_front_view_base_and_tcp.png)

![H2 官方手腕与 Wuji Hand 2.2 装配核验](docs/images/h2_wuji_hand2_assembly.png)

### 2. MuJoCo 严苛仿真多轮迭代结果（含静摩擦 + 20% 负载失配 + 3 ms 延迟 + 编码器噪声）
在 100 Hz 控制周期、Stribeck 静摩擦、手部未建模额外质量 +20% 的严苛仿真中，通过 5 轮控制器迭代（完整跑通三阶段 138 次到位与原有评估脚本）：
- **最坏重复定位精度 RP**：`3.9614 mm` → **`0.0455 mm`**
- **最坏绝对定位精度 AP**：`126.6196 mm` → **`0.0221 mm`**
- **点间距误差 AD**：`39.7578 mm` → **`0.0185 mm`**，峰值力矩仅占用 **`23.58%`**

![五轮控制器迭代与收敛曲线](docs/images/sim_controller_iterations.png)

### 3. 三阶段 24 个测量点空间分布（RP 3 点 + 标定 18 点 + AP 3 点）
全部 24 点满足：IK 精确可达、7 关节距限位 ≥ `17.37°`、机身与路径保守净空 ≥ `30.45 mm`、18 点标定条件数 `2.88`、四相机视野无遮挡。

![H2 + Wuji Hand 2 三阶段动捕测量点空间分布](docs/images/waypoints_3d_and_views.png)

> 详细控制算法、全部参数表、九组寻优与选点几何依据，见 [docs/arm_control_and_waypoints.md](docs/arm_control_and_waypoints.md)。

---

## 二、目录结构与各文件夹用途

```text
h2_arm_accuracy/
├── README.md                              # 本说明文档
├── requirements-sim.txt                   # .venv 仿真环境依赖锁定（含 mujoco）
├── assets/                                # 机器人与连接件 3D 模型
│   ├── h2_official/                       # [内置只读] 宇树官方 H2.urdf 与校验信息
│   ├── wuji_hand2/                        # [官方清单] Wuji Hand 2.2 来源清单（大网格由脚本下载缓存，不入 Git）
│   ├── h2_wuji2/                          # [集成模型] H2 + Wuji Hand 2.2 合并 URDF（完整版 / 刚体等效版）与惯量摘要
│   └── bracket_cad/                       # [你来放文件] 后续拿到 4 球反光连接件 STL/STEP 放这里
├── sim/                                   # [MuJoCo 模型] 7 轴 / 27 轴 H2+Wuji Hand 2 物理仿真 XML
├── config/                                # 配置文件与模板
│   ├── arm_controller.yaml                # [最终参数] 分轴 kp/kd/ki、重力与自适应补偿限幅、实机安全起步系数
│   ├── waypoints_h2_wuji2.json            # [正式点表] 经 IK/避碰/视野验证的三阶段 24 个测试点
│   ├── wuji_hand2_mount.yaml              # [安装参数] 手腕到 Wuji Hand 2 的转接厚度与朝向（实测后改一行即可重生成）
│   ├── h2_right_arm_kinematics.yaml       # [参考快照] 官方 H2 右臂关节参数与 STL 尺寸
│   ├── tcp_marker_offset.yaml             # [复制填写] 拿到真实 4 球连接件后填写的偏移模板
│   ├── sim_physics.yaml / sim_realistic.yaml # 名义 / 严苛扰动 MuJoCo 物理参数
│   └── cameras_sim.yaml / tcp_marker_offset_sim.yaml # 仿真用四相机与占位四球偏置（实机前替换）
├── src/                                   # [核心源码] 二次开发主要改这里
│   ├── h2_accuracy/                       # 纯 Python 离线精度分析库（FK、动力学、STL、Motive IO、RP/标定/AP）
│   ├── h2_control/                        # 精密控制库（多初值 DLS IK、避碰与视野、五次轨迹/进近、自适应控制、实机 DDS）
│   └── h2_sim/                            # MuJoCo 仿真运行时（Stribeck 摩擦、控制延迟、编码器噪声、arm_sdk 电机模型）
├── scripts/                               # [命令行入口] 日常运行直接调这些脚本
│   ├── run_arm_experiment.py              # 统一实验执行器（支持 --mode sim / real / --dry-run）
│   ├── design_waypoints.py                # 可复现三阶段选点优化与几何体检
│   ├── tune_and_benchmark_sim.py          # MuJoCo 参数搜索与五轮完整三阶段基准对比
│   ├── fetch_wuji_hand2.py / build_h2_wuji2_model.py # 下载官方 Wuji Hand 2 与重建合并 URDF/MJCF
│   ├── inspect_h2_model.py                # 查看关节参数、测连接件 STL 尺寸、算 T_tcp_rb
│   ├── eval_repeatability.py              # 阶段 1 离线分析：3×20 重复定位精度 RP
│   ├── calibrate_world_to_torso.py        # 阶段 2 离线分析：15–18 姿态世界系↔胸部标定 + LOOCV
│   └── eval_accuracy.py                   # 阶段 3 离线分析：3×20 绝对定位精度 AP 与点间距 AD
├── docs/                                  # 专题文档、高清配图与小体积仿真证据
│   ├── arm_control_and_waypoints.md       # 阶段 B 专题：arm_sdk 协议、五轮仿真调参、24 点选点依据
│   ├── wuji_hand2_integration.md          # 阶段 A 专题：官方 Wuji Hand 2.2 装配、坐标系与交叉验证
│   ├── h2_model_and_stl_reference.md      # H2 坐标系、关节参数、STL 尺寸与连接件偏移求法
│   ├── optitrack_4cam_guide.md            # 4 台 OptiTrack 相机新手现场操作指南
│   ├── interface_with_arm_motion.md       # 动作端与离线分析端的数据文件格式约定
│   ├── benchmarks/                        # 可追溯仿真汇总 JSON 与代表到位曲线 CSV
│   └── images/                            # 全套中文示意图与仿真结果图
├── data/                                  # [运行数据] raw/ processed/ results/（已被 .gitignore 忽略）
└── tests/                                 # [自动化测试] 103 项全覆盖回归测试
```

---

## 三、怎么使用

系统 Python 仅依赖 `numpy / scipy / matplotlib / pyyaml`（用于全部离线分析、IK、选点和干跑校验）；MuJoCo 隔离在项目 `.venv/` 中。

### 1. 本地演练与 MuJoCo 全流程仿真

```bash
cd /home/nb2624/h2_arm_accuracy

# ① 离线检查正式点表与整段轨迹（不启动仿真、不连接机器人）
python3 scripts/run_arm_experiment.py --mode real --dry-run

# ② 用最终控制器在严苛 MuJoCo 仿真中跑通三阶段（RP 3×20 → 标定 18 点 → AP 3×20）并自动出评估报告
.venv/bin/python scripts/run_arm_experiment.py --mode sim --evaluate

# ③ 重现选点、九组参数搜索、五轮迭代基准与重绘报告图
python3 scripts/design_waypoints.py
.venv/bin/python scripts/tune_and_benchmark_sim.py --tune
python3 scripts/render_control_report.py
```

### 2. 去实验室实机部署（按顺序 4 步）

1. **布好 4 台 OptiTrack 相机**：按 [docs/optitrack_4cam_guide.md](docs/optitrack_4cam_guide.md) 标定相机、用 L-Frame 设世界原点、建 4 球刚体。
2. **拿到真实 4 球连接件 3D 模型后**：放入 `assets/bracket_cad/`，复制 [config/tcp_marker_offset.yaml](config/tcp_marker_offset.yaml) 填入装配与 4 球球心，运行 `inspect_h2_model.py --offset ... --write-offset data/processed/tcp_marker_offset.yaml` 算出真实 `T_tcp_rb`（若同时测得实际手腕转接件厚度，修改 `config/wuji_hand2_mount.yaml` 后执行 `scripts/build_h2_wuji2_model.py` 一键重建模型）。
3. **运行实机 `rt/arm_sdk` 实验**：先确认 H2 处于站立模式（FSM `4` 或 `703`），使用 `scripts/run_arm_experiment.py --mode real`（内置从 **50% 增益 / 50% 速度** 安全起步、左臂/头部保持、权重平滑淡入淡出、`Ctrl+C` 急停释放与 `DisableArmSDK()` 兜底），自动导出 `events.csv` 和 `joints.csv`。
4. **把实测动捕 CSV 与日志放入 `data/raw/<日期>/`，运行三阶段离线分析**：
   - 阶段 1：`scripts/eval_repeatability.py` → 输出 `rp_summary.csv`、`rp_deviations.png`
   - 阶段 2：`scripts/calibrate_world_to_torso.py` → 输出 `world_to_torso_calib.yaml`、`calib_residuals.csv`
   - 阶段 3：`scripts/eval_accuracy.py` → 输出 `ap_summary.csv`、`ap_distances.csv`、`ap_errors.png`

---

## 四、怎么开发与验证

- **改控制 / IK / 选点 / 实机 DDS**：都在 `src/h2_control/` 下（`model.py`、`ik.py`、`geometry.py`、`trajectory.py`、`controller.py`、`experiment.py`、`real.py`），模块解耦、不强绑 MuJoCo 或 SDK。
- **改离线精度算法或 Motive 解析**：都在 `src/h2_accuracy/` 下（`kinematics.py`、`urdf_dynamics.py`、`io_utils.py`、`repeatability.py`、`calibration.py`、`accuracy.py`）。
- **改完代码跑全套 103 项回归测试**：

```bash
# 系统 Python（离线分析、IK、选点、控制数学与实机安全逻辑）
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python3 -m unittest discover -s tests -v

# 虚拟环境（额外运行全部 MuJoCo 物理动力学与闭环仿真测试）
PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -v
```

---

## 五、专题文档导航

- [精密控制、五轮仿真迭代与三阶段选点依据](docs/arm_control_and_waypoints.md)
- [官方 Wuji Hand 2.2 装配与动力学验证](docs/wuji_hand2_integration.md)
- [H2 官方模型、坐标系、STL 尺寸与偏移求法](docs/h2_model_and_stl_reference.md)
- [四台 OptiTrack 相机现场操作指南](docs/optitrack_4cam_guide.md)
- [动作日志与离线分析数据接口约定](docs/interface_with_arm_motion.md)
- [官方 H2 模型来源与校验](assets/h2_official/README.md)
