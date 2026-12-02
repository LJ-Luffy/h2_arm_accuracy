# 动作脚本交给分析端的四份数据

一次实验交付一份 `waypoints.json` 和每个阶段对应的 `mocap.csv`、`events.csv`、`joints.csv`。每个阶段单独录一个 Take，三个 CSV 内的时间都用**同一 Take 开始后的秒**。动作程序负责到点、保持和记录，分析脚本离线读文件。

## 1. 事先约定目标

动作端和分析端用同一份官方运动学模型。标准 H2 使用随工程提供的 `assets/h2_official/H2.urdf`（宇树 `unitree_ros` 提交 `2ded279`），也可使用由它导出的 `config/h2_right_arm_kinematics.yaml`。[模型来源与校验值](../assets/h2_official/README.md)

复制 `config/waypoints_template.json`。三个列表的 `point_id` 要与事件日志逐字一致。

| 列表 | 点位 | 每点 trials | 需要填写 |
|---|---|---:|---|
| rp | A、B、C | 20 | 填动作端约定的可达目标；同一点每次保持同一目标姿态及进近动作 |
| calib | K01…K18 | 1 | 可以删去末尾 1–3 行，保留 15–18 个不同姿态；位置覆盖左右、前后、高低，并改变腕姿，保证预测球心具有足够空间跨度 |
| ap | D、E、F | 20 | 预先确定三个独立于标定的目标；逐点填 `target_position_m`，需要姿态准确度时也填 `target_quaternion_xyzw` |

`target_frame` 为 `torso_link`。`tcp_link` 与偏移文件须相同，标准 H2 默认 `right_hand_link`。若使用官方 H2 Plus，手掌系为 `right_hand_C_MC`，同时核对目标姿态和已测安装偏移。位置是该 TCP 原点在胸部系中的 [x,y,z]，单位 m，姿态是把 TCP 局部向量变换到胸部系的单位四元数 [x,y,z,w]。动作端若以关节角定义目标，则 `q_target_rad` 填 7 个目标角，用选定模型的 FK 生成 AP 的理论目标；在采样前保存好，保持与动作指令一致。模板中的 null 表示待填，不能作为机器人动作命令。

## 2. 写出实测角和到位时刻

关节反馈来自 `rt/lowstate` 的 `motor_state[i].q`，单位 rad。右臂的 q1…q7 依次为肩 pitch/roll/yaw、肘、腕 roll/pitch/yaw，对应索引 22、23、24、25、26、27、28。`rt/arm_sdk` 承载动作命令。阶段 2 的关节输入取实测反馈，命令值填在点位表里。[宇树 SDK 的 H2 实例与索引定义](https://github.com/unitreerobotics/unitree_sdk2_python/blob/e6cd8afe63fd577c047aaa67111ebf400c433f61/example/h2/high_level/h2_arm_sdk_dds_example.py)

`joints.csv` 连续采集，示例中的数值仅说明格式。

```csv
time_s,q1,q2,q3,q4,q5,q6,q7
0.000,-0.2,-0.1,0.0,0.5,0.0,0.1,0.0
0.020,-0.2,-0.1,0.0,0.5,0.0,0.1,0.0
```

`events.csv` 的一行代表一次**实际到位**。动作端判断到位时打时间戳，随后保持静止，超过等待和取窗总时长后才开始下一动作。以下截取 RP 的开头。

```csv
time_s,stage,point_id,trial,event
1.000,rp,A,0,initial
8.000,rp,A,1,arrived
15.000,rp,B,1,arrived
22.000,rp,C,1,arrived
29.000,rp,A,2,arrived
```

阶段 1 先单记一次初始点（`initial`、`trial=0`），离开再进近；之后按 A→B→C 循环 20 轮。每个点的有效序号为 1…20。阶段 2 每个新点记 `calib`、`trial=1`。阶段 3 独立三点同样各 20 次。阶段 2、3 若记录初始点，同样用 `initial` / 0，分析自动跳过。导入文件内同一阶段、点名、序号必须唯一。无效到位在原始记录中保留原因，补采后将有效样本与对应事件整理到分析输入，维持真实时间和进近次序。

## 3. 时间如何对上

Motive Take 自带 `Time (Seconds)`；机器人单调时钟、ROS 时间或 Unix 时间先换成这条时间轴。可使用带共同时间戳的触发/时间码，或在开始、结束各打一个两边都能识别的同步动作，分别记下两端配对时刻。若设备独立计时，在采集端或整理时由这两对时刻求 `t_take = a*t_robot + b`，用中间的另一同步事件核验误差，原始时刻和映射系数一并保存。导出子片段后确认首帧时间是否改变。动作日志、实测角均应用同一映射；每个流内时间严格递增。

默认窗口是 `[t_arrived+2.5, t_arrived+3.5)`。不同流在同一窗内各自平均，关节和动捕可有不同采样率。每个窗的有效帧要达到期望帧数的 90%，至少两帧；连续空缺超过 0.1 s（低帧率时取两帧间隔中较大者）会报错。保留原始帧率及缺失状态，以便查遮挡或时钟问题。合格窗口中的位置取算术均值，四元数采用 Markley 平均。

## 4. 交付动捕文件

可直接交带多行表头的 Motive Take CSV，包含目标刚体的世界位置和 Quaternion。多刚体时分析命令用 `--rigid-body` 指定名字。也可交单个刚体的简化文件，列如下；位置是刚体 Pivot 在世界系 W 中的米制坐标，单位四元数将刚体局部向量转入 W。`tracked` 可省，0 表示此帧失跟。

```csv
time_s,x_m,y_m,z_m,qx,qy,qz,qw,tracked
0.000,0.30,1.05,-0.16,0,0,0,1,1
0.010,,,,,,,,0
```

仅位置计算时可整体省略四个姿态列。AP 从有非零平移偏移的刚体还原 TCP 需要实测姿态；建议三阶段一律保存全位姿。保留空值和掉帧，不对失跟时段补零。原始 Take 建议放在 `data/raw/<实验>/<阶段>/`，结果目录与每次实验绑定。[4 相机录制指南](optitrack_4cam_guide.md)
