# 官方 H2 运动学模型

本目录的 `H2.urdf` 是工程默认使用的标准 H2 模型。保留了宇树发布的原始字节和换行符。其再分发许可见本目录的 [LICENSE](LICENSE)。

| 来源项 | 固定值 |
|---|---|
| 官方文件 | [unitreerobotics/unitree_ros · robots/h2_description/H2.urdf](https://github.com/unitreerobotics/unitree_ros/blob/2ded279cfb3207d410b1ade88303e1a8971b0ac3/robots/h2_description/H2.urdf) |
| 上游提交 | [2ded279cfb3207d410b1ade88303e1a8971b0ac3](https://github.com/unitreerobotics/unitree_ros/commit/2ded279cfb3207d410b1ade88303e1a8971b0ac3)，2026-11-04，`fix h2 wrist_pitch_joint location, add H2-A` |
| 文件 SHA256 | `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571` |

从项目根目录运行以下命令可离线核对文件和运动学。YAML 中还保留了九个配套 STL 的尺寸、局部范围和表面质心。生成这些数值的网格已逐一对照同版本的官方 Git blob。需要用 CAD 检查手掌贴合或重测尺寸时，给检查脚本传入 `--mesh-dir` 和配套网格目录。[参数快照](../../config/h2_right_arm_kinematics.yaml) · [同版本官方网格](https://github.com/unitreerobotics/unitree_ros/tree/2ded279cfb3207d410b1ade88303e1a8971b0ac3/robots/h2_description/meshes)

```bash
sha256sum assets/h2_official/H2.urdf
python3 scripts/inspect_h2_model.py
```

## 为什么要固定腕轴版本

与修复前的官方文件及部分 vendor URDF 相比，修复版把 `right_wrist_pitch_joint` 的原点沿其父系平移 (+41.013, 0, +1) mm，把 `right_wrist_yaw_joint` 的原点沿其父系平移 (−41.013, 0, −1) mm。两处变化在零位抵消；单独把腕 pitch 转到 0.5 rad，手原点的 FK 结果就相差 **20.30 mm**。标定用的 FK、生成 AP 指令目标的模型以及连接件偏移必须对应同一实物。[两种腕部的完整参数](../../docs/h2_model_and_stl_reference.md)

## 核对和切换其它官方型号

H2-A 在胸部到右手的整条链上与标准 H2 一致。H2 Plus 的七个转动关节也一致，固定手端为 `right_hand_C_MC`，相对腕 yaw 的 rpy 为 (1.57, 0, 1.57) rad。即使手原点重合，旧手系内的偏移和目标姿态也需要换算到新手系。重新确认安装关系后，再标定世界系外参。[官方 H2-A](https://github.com/unitreerobotics/unitree_ros/blob/2ded279cfb3207d410b1ade88303e1a8971b0ac3/robots/h2_description/H2-A.urdf) · [官方 H2 Plus](https://github.com/unitreerobotics/unitree_ros/blob/2ded279cfb3207d410b1ade88303e1a8971b0ac3/robots/h2_plus/H2_Plus.urdf)

以 H2 Plus 为例，以下命令从项目根目录下载固定版本、与内置 H2 比较，再导出该型号的 YAML。已有该文件时可直接将 `MODEL` 设为其路径，执行最后两行。

```bash
UPSTREAM=https://raw.githubusercontent.com/unitreerobotics/unitree_ros/2ded279cfb3207d410b1ade88303e1a8971b0ac3
MODEL=data/raw/H2_Plus.urdf
curl -fL "$UPSTREAM/robots/h2_plus/H2_Plus.urdf" -o "$MODEL"
python3 scripts/inspect_h2_model.py --compare "$MODEL"
python3 scripts/inspect_h2_model.py --urdf "$MODEL" --write-config data/processed/h2_plus.yaml
```

阶段 2 给 `calibrate_world_to_torso.py` 加上 `--model data/processed/h2_plus.yaml` 或直接传 `--model "$MODEL"`。在点表和偏移文件中都填写实际使用的 TCP 连杆。其它型号同样先检查七关节顺序、轴向、限位和固定手端，再生成该型号的快照。
