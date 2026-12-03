# H2 右臂 + Wuji Hand 2 定位精度实验

用四台 OptiTrack 相机评估 H2 右臂的重复定位精度 RP、绝对定位精度 AP 与点间距误差 AD。支持纯 Python 离线分析、MuJoCo 闭环仿真，以及按需加载的 H2 `arm_sdk` 实机执行器。

**阶段 B 入口：[控制器、五轮仿真结果与三阶段选点依据](docs/arm_control_and_waypoints.md)**。正式点表为 [waypoints_h2_wuji2.json](config/waypoints_h2_wuji2.json)，默认 TCP 为 `right_wrist_yaw_link`。仿真使用明确标注的占位四球偏置；实机需替换真实连接件参数并重新验证。

![五轮控制器迭代](docs/images/sim_controller_iterations.png)

## 快速使用

系统 Python 仅依赖 `numpy/scipy/matplotlib/pyyaml`；MuJoCo 在已有 `.venv` 中隔离运行。不要向系统 Python 安装仿真或 DDS 依赖。

```bash
# 只检查点位与整段轨迹，不导入 MuJoCo 或连接机器人
python3 scripts/run_arm_experiment.py --mode real --dry-run

# 最终控制器：RP 3×20 → 标定 18 姿态 → AP 3×20，自动调用原评估脚本
.venv/bin/python scripts/run_arm_experiment.py --mode sim --evaluate

# 可复现选点、九组参数搜索、五轮完整基准、额外鲁棒性场景
python3 scripts/design_waypoints.py
.venv/bin/python scripts/tune_and_benchmark_sim.py --tune
python3 scripts/render_control_report.py

# 两套环境的完整回归测试
python3 -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s tests -v
```

输出位于 `data/results/`，原始 CSV 不进入 Git；小体积证据、配置校验值与代表曲线保存在 [docs/benchmarks/](docs/benchmarks/)。实机命令、软件保护边界与时间同步要求见[专题文档](docs/arm_control_and_waypoints.md)。

## 数据与实验约定

| 阶段 | 点位与次数 | 输出 |
|---|---|---|
| 1：RP | 初始点独立记录；A/B/C 各 20 次 | `rp_summary.csv` |
| 2：外参 | K01–K18，各 1 次；使用实测关节角 | 标定 RMSE、LOOCV、双向外参 |
| 3：AP | 独立 D/E/F，各 20 次 | AP、AD、RP |

每次规划到位后等待 2.5 s，再对 1 s 窗口统计。`torso_link` 为基系，X 向前、Y 向左、Z 向上；米、弧度、四元数 `xyzw`。每阶段导出 `mocap.csv`、`events.csv`、`joints.csv`。实机动捕来自外部采集，必须与关节/事件日志对齐时钟。

历史纯 H2 数据仍可用原脚本分析；其 `right_hand_link` TCP 与阶段 B 腕部 TCP 需要分别配置，不能混用点表与标定文件。

```bash
# 原有离线示例：不需要 MuJoCo
python3 scripts/generate_demo_data.py --out data/raw/demo
python3 scripts/eval_repeatability.py \
  --mocap data/raw/demo/rp/mocap.csv --events data/raw/demo/rp/events.csv \
  --out data/results/demo/rp
python3 scripts/calibrate_world_to_torso.py \
  --mocap data/raw/demo/calib/mocap.csv --events data/raw/demo/calib/events.csv \
  --joints data/raw/demo/calib/joints.csv --offset data/raw/demo/offset.yaml \
  --out data/results/demo/calib
python3 scripts/eval_accuracy.py \
  --mocap data/raw/demo/ap/mocap.csv --events data/raw/demo/ap/events.csv \
  --waypoints data/raw/demo/waypoints.json --offset data/raw/demo/offset.yaml \
  --calibration data/results/demo/calib/world_to_torso_calib.yaml \
  --out data/results/demo/ap
```

## 导航

- [阶段 B：精密控制与正式选点](docs/arm_control_and_waypoints.md)
- [阶段 A：官方 Wuji Hand 2.2 装配与动力学验证](docs/wuji_hand2_integration.md)
- [H2 模型、坐标系与连接件偏置](docs/h2_model_and_stl_reference.md)
- [四相机 OptiTrack 操作指南](docs/optitrack_4cam_guide.md)
- [动作日志与离线分析接口](docs/interface_with_arm_motion.md)
- [官方 H2 模型来源](assets/h2_official/README.md)
