# 本机 H2 模型来源

模型包位于 `/home/nb2624/h2_nav/src/h2_description/`。默认解析 `urdf/H2.urdf` 和 `meshes/*.stl`。上游版本与许可见该包的 `UPSTREAM.md` 和 `LICENSE`。本工程保留提取出的关节和几何数值。分析可以直接读 [YAML 快照](../../config/h2_right_arm_kinematics.yaml)。

两份 JT128 模型位于同一 `urdf/` 目录。腕部的具体差异和三份文件的核查命令见[模型实测记录](../../docs/h2_model_and_stl_reference.md)。新连接件的原始 STEP/STL 放在相邻的 `assets/bracket_cad/`，保留模型单位、局部坐标轴及装配基准。
